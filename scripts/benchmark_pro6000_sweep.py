"""Bridge27575 full-training benchmark: global batch128, five microbatches x checkpoint on/off."""
import argparse,csv,json,os,statistics,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MICROS=[8,16,32,64,128]
RUN=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_vq_minivla_15k')

def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def summarize(rows):
 good=[r for r in rows if r.get('status')=='ok']
 fastest=min(good,key=lambda r:(r['mean_seconds'], -r['peak_allocated_gib'])) if good else None
 fullest=max(good,key=lambda r:r['peak_allocated_gib']) if good else None
 safe=[r for r in good if r['peak_reserved_gib']<=r['gpu_total_gib']*.9]
 recommended=min(safe,key=lambda r:r['mean_seconds']) if safe else fastest
 return {'results':rows,'fastest':fastest,'highest_memory_use':fullest,'recommended_with_10pct_memory_headroom':recommended,
         'note':'Speed is the primary criterion; filling VRAM is not itself a performance gain. Headroom uses PyTorch peak reserved memory, not a guarantee for all future batches.'}

def worker(a):
 os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
 import torch
 from train_bridge27575_resumable import build
 from resume_state import file_sha
 result={'microbatch':a.micro,'accumulation':128//a.micro,'global_batch':128,'checkpointing':a.checkpoint=='on','status':'error'}
 try:
  cfg=json.loads((a.run_dir/'run.json').read_text())['training'];cfg=dict(cfg)
  # The benchmark owns no production checkpoints; originals remain untouched.
  cfg['source_sha256']={};cfg['batch_size']=a.micro;cfg['grad_accum']=128//a.micro
  import importlib.metadata as md
  cfg['torch_version']=md.version('torch')
  if cfg['batch_size']*cfg['grad_accum']!=128:raise RuntimeError('Global batch must be128')
  if not torch.cuda.is_available() or 'Blackwell' not in torch.cuda.get_device_name(0):raise RuntimeError('Requires Blackwell GPU')
  result.update(gpu=torch.cuda.get_device_name(0),gpu_total_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                torch=torch.__version__,cuda=torch.version.cuda,production_config=cfg,worker_sha256=file_sha(Path(__file__)))
  model,opt,scheduler,it,microbatch,vq=build(cfg)
  if a.checkpoint=='off':model.llm_backbone.llm.gradient_checkpointing_disable()
  assert bool(model.llm_backbone.llm.is_gradient_checkpointing)==(a.checkpoint=='on')
  model.train();torch.cuda.reset_peak_memory_stats();timings=[]
  for step in range(a.warmup+a.steps):
   opt.zero_grad(set_to_none=True);torch.cuda.synchronize();started=time.perf_counter();losses=[]
   for _ in range(cfg['grad_accum']):
    loss,ids=microbatch()
    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
    (loss/cfg['grad_accum']).backward();losses.append(loss.detach())
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   if not torch.isfinite(norm):raise RuntimeError('Non-finite gradient')
   opt.step();scheduler.step();torch.cuda.synchronize();seconds=time.perf_counter()-started
   record={'step':step+1,'warmup':step<a.warmup,'seconds':seconds,'loss':float(torch.stack(losses).mean())}
   with (a.case_dir/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   print(json.dumps(record),flush=True)
   if step>=a.warmup:timings.append(seconds)
  result.update(status='ok',mean_seconds=statistics.mean(timings),median_seconds=statistics.median(timings),
   std_seconds=statistics.stdev(timings) if len(timings)>1 else 0,samples_per_second=128/statistics.mean(timings),
   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
   measured_steps=len(timings),warmup_steps=a.warmup)
 except Exception as e:
  result.update(status='oom' if isinstance(e,torch.cuda.OutOfMemoryError) or 'out of memory' in str(e).lower() else 'error',error=repr(e),traceback=traceback.format_exc())
  print(result['traceback'],flush=True)
 finally:save(a.case_dir/'result.json',result)
 return 0 if result['status'] in ('ok','oom') else 1

def parent(a):
 a.output.mkdir(parents=True,exist_ok=False)
 cfg=json.loads((a.run_dir/'run.json').read_text())
 save(a.output/'protocol.json',{'source_run':str(a.run_dir),'source_configuration':cfg,'microbatches':MICROS,'global_batch':128,
  'warmup_steps':a.warmup,'measured_steps':a.steps,'initialization':'fresh base VLM per process; no production run writes',
  'checkpoint_scope':'LLM activation checkpointing only, matching existing training setting','timing':'end-to-end optimizer update including data preprocessing and accumulation; excludes model startup',
  'memory':'PyTorch allocated/reserved peaks across warmup+measured steps, including AdamW state initialization'})
 rows=[]
 for micro in MICROS:
  for checkpoint in ['on','off']:
   case=a.output/f'micro{micro}-checkpoint-{checkpoint}';case.mkdir()
   command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--run-dir',str(a.run_dir),'--case-dir',str(case),
    '--micro',str(micro),'--checkpoint',checkpoint,'--warmup',str(a.warmup),'--steps',str(a.steps)]
   print('CASE_START',case.name,flush=True)
   with (case/'worker.log').open('w') as log:
    try:done=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=a.case_timeout)
    except subprocess.TimeoutExpired:done=None
   path=case/'result.json'
   if path.exists():row=json.loads(path.read_text())
   else:
    row={'microbatch':micro,'accumulation':128//micro,'checkpointing':checkpoint=='on','status':'timeout' if done is None else 'process_failed',
     'returncode':None if done is None else done.returncode,'error':'See worker.log; host OOM/kill is distinct from CUDA OOM'}
    save(path,row)
   rows.append(row);summary=summarize(rows);save(a.output/'summary.json',summary)
   columns=['microbatch','accumulation','checkpointing','status','mean_seconds','median_seconds','std_seconds','samples_per_second','peak_allocated_gib','peak_reserved_gib','gpu_total_gib','error']
   with (a.output/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
   lines=['| micro | accum | checkpoint | status | s/step | allocated GiB | reserved GiB |','|---:|---:|---|---|---:|---:|---:|']
   for r in rows:
    n=lambda k:f'{r[k]:.3f}' if k in r else '-'
    lines.append(f"| {r['microbatch']} | {r['accumulation']} | {r['checkpointing']} | {r['status']} | {n('mean_seconds')} | {n('peak_allocated_gib')} | {n('peak_reserved_gib')} |")
   (a.output/'summary.md').write_text('\n'.join(lines)+'\n')
   print('CASE_FINISHED',json.dumps({k:v for k,v in row.items() if k not in ('production_config','traceback')}),flush=True)
 print('SWEEP_FINISHED',a.output,flush=True)
 print(json.dumps({k:v for k,v in summarize(rows).items() if k!='results'},indent=2),flush=True)
 return 0 if any(r['status']=='ok' for r in rows) else 1

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,default=RUN)
 p.add_argument('--output',type=Path);p.add_argument('--warmup',type=int,default=3);p.add_argument('--steps',type=int,default=10)
 p.add_argument('--case-timeout',type=int,default=900);p.add_argument('--worker',action='store_true')
 p.add_argument('--case-dir',type=Path);p.add_argument('--micro',type=int,choices=MICROS);p.add_argument('--checkpoint',choices=['on','off'])
 a=p.parse_args()
 if a.warmup<1 or a.steps<2:p.error('Require warmup>=1 and steps>=2')
 if a.worker:
  if a.case_dir is None or a.micro is None or a.checkpoint is None:p.error('Worker arguments missing')
  return worker(a)
 if a.output is None:a.output=ROOT/'outputs'/('pro6000-sweep-'+os.environ.get('SLURM_JOB_ID',time.strftime('%Y%m%d-%H%M%S')))
 return parent(a)
if __name__=='__main__':sys.exit(main())
