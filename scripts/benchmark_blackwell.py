"""Independent short training benchmark; leaves production run paused and untouched."""
import os,json,time,gc,statistics,copy
from pathlib import Path
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
os.environ['WANDB_MODE']='disabled'
import torch
# Do not import the old torch2.2 FlashAttention binary from the inherited environment.
import transformers.utils
import transformers.utils.import_utils
transformers.utils.is_flash_attn_2_available=lambda:False
transformers.utils.import_utils.is_flash_attn_2_available=lambda:False
from train_blackwell_benchmark_worker import build
from resume_state import atomic_json,file_sha
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k')
DEST=ROOT/'outputs'/('blackwell-benchmark-'+os.environ['SLURM_JOB_ID'])
DEST.mkdir(parents=True,exist_ok=False)
assert (SOURCE/'PAUSE').exists(),'Production must stay paused'
config=json.loads((SOURCE/'run.json').read_text())['training']
import importlib.metadata as meta
config['torch_version']=meta.version('torch');config['source_sha256']={}
atomic_json(DEST/'protocol.json',{'production_run':str(SOURCE),'mode':'fresh-base-VLM timing only; no production checkpoint writes',
 'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'worker_sha256':file_sha(ROOT/'scripts/train_blackwell_benchmark_worker.py'),
 'global_batch':256,'train_stage':config['train_stage'],'warmup_updates':2,'measured_updates':4,'microbatches':[2,8]})
print('BENCHMARK_START',torch.__version__,torch.cuda.get_device_name(0),flush=True)
results=[]
for micro in [2,8]:
 cfg=copy.deepcopy(config);cfg['batch_size']=micro;cfg['grad_accum']=256//micro
 model,opt,sched,iterator,microbatch,vq=build(cfg);model.train();torch.cuda.reset_peak_memory_stats()
 timings=[]
 for step in range(1,7):
  opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter();losses=[]
  for _ in range(cfg['grad_accum']):
   loss,_=microbatch();assert torch.isfinite(loss);(loss/cfg['grad_accum']).backward();losses.append(loss.detach())
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();sched.step();torch.cuda.synchronize()
  seconds=time.perf_counter()-start
  row={'microbatch':micro,'accumulation':cfg['grad_accum'],'step':step,'seconds':seconds,'loss':float(torch.stack(losses).mean()),'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30}
  print(json.dumps(row),flush=True)
  with (DEST/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if step>2:timings.append(seconds)
 result={'microbatch':micro,'mean_seconds_per_step':statistics.mean(timings),'median_seconds_per_step':statistics.median(timings),'measured_steps':len(timings),'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30,'A40_baseline_seconds':25.87,'speedup_vs_A40_micro2':25.87/statistics.mean(timings)}
 results.append(result);atomic_json(DEST/'summary.json',results)
 del model,opt,sched,iterator,microbatch,vq;gc.collect();torch.cuda.empty_cache()
print('BENCHMARK_COMPLETE',DEST,flush=True)
