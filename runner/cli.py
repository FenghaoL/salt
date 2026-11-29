"""Portable Great Lakes workflow. The control plane uses only the Python standard library."""
import argparse,copy,datetime,hashlib,json,os,re,shlex,signal,subprocess,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runner/runtime'
sys.path.insert(0,str(RUNTIME))
from resume_state import atomic_json,exclusive_lock,file_sha,fingerprint
TASKS=['widowx_spoon_on_towel','widowx_carrot_on_plate','widowx_stack_cube','widowx_put_eggplant_in_basket']
STOP=False

def load(path):return json.loads(Path(path).read_text())
def resolve_path(value,base):
 value=os.path.expandvars(os.path.expanduser(value))
 if '$' in value:raise ValueError('Unresolved environment variable in path: '+value)
 p=Path(value);return os.path.abspath(str(base/p if not p.is_absolute() else p))
def machine_config(path):
 path=Path(path).resolve();m=load(path)
 m['paths']={k:resolve_path(v,path.parent) for k,v in m['paths'].items()}
 return m

def environment(machine,cpus):
 p=machine['paths'];env=os.environ.copy()
 env.update(PYTHONPATH=os.pathsep.join([str(RUNTIME),p['vq_root'],p['openvla_root'],p['simpler_root']]),
            SALT_OPENVLA_ROOT=p['openvla_root'],SALT_VQ_ROOT=p['vq_root'],PRISMATIC_DATA_ROOT=p['data_root'],
            MS2_REAL2SIM_ASSET_DIR=p['sim_assets'],MS_ASSET_DIR=p['sim_assets'],OMP_NUM_THREADS=str(cpus),
            TOKENIZERS_PARALLELISM='false',TF_CPP_MIN_LOG_LEVEL='2',WANDB_MODE='disabled',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
 for k in ['DISPLAY','XAUTHORITY','WAYLAND_DISPLAY']:env.pop(k,None)
 return env

def validate_experiment(e,m):
 t=e['training'];s=m['slurm'];v=e['evaluation']
 if not re.fullmatch(r'[A-Za-z0-9_-]+',e['name']):raise ValueError('Unsafe experiment name')
 if not 0<t['decay_start']<t['steps']-1:raise ValueError('Decay start must precede final update')
 if t['global_batch']<t['microbatch'] or t['global_batch']%t['microbatch']:raise ValueError('global_batch must be divisible by microbatch')
 if not 0<t['final_learning_rate']<=t['learning_rate']:raise ValueError('Invalid learning-rate range')
 if min(t['checkpoint_every'],t['shuffle_buffer'],t['selection_episodes'],s['train_cpus'],s['eval_cpus'])<1:raise ValueError('Counts must be positive')
 h,mi,se=map(int,s['walltime'].split(':'));wall=h*3600+mi*60+se
 if mi>=60 or se>=60 or not 0<s['save_margin_seconds']<wall-60:raise ValueError('Invalid walltime/save margin')
 if s['account'] in ['', 'YOUR_ACCOUNT']:raise ValueError('Set your Slurm account')
 if v['episodes_per_task']<1 or v['max_steps']<1:raise ValueError('Invalid evaluation length')
 if not set(v.get('tasks',TASKS))<=set(TASKS):raise ValueError('Unknown WidowX task')

def probe(python,modules,env):
 code='import importlib.util,importlib.metadata as m,json; names='+repr(modules)+'; print(json.dumps({"missing":[n for n in names if importlib.util.find_spec(n) is None],"torch_version":m.version("torch"),"tensorflow_version":m.version("tensorflow")}))'
 r=subprocess.run([python,'-c',code],env=env,text=True,capture_output=True,timeout=90)
 if r.returncode:raise RuntimeError('Environment check failed: '+r.stderr[-1200:])
 result=json.loads(r.stdout.splitlines()[-1])
 if result['missing']:raise RuntimeError('Missing modules: '+', '.join(result['missing']))
 return result

def preflight(m,e,fast=False):
 validate_experiment(e,m);p=m['paths'];t=e['training']
 for key in ['train_python','data_root','selection','statistics','base_vlm','vq_dir','openvla_root','vq_root']:
  if not Path(p[key]).exists():raise FileNotFoundError('Missing '+key+': '+p[key])
 if not (Path(p['data_root'])/'bridge_orig/1.0.0/dataset_info.json').is_file():raise FileNotFoundError('Expected Bridge TFDS at data_root/bridge_orig/1.0.0')
 selection=load(p['selection']);indices=selection['indices']
 if len(indices)!=t['selection_episodes'] or selection['num_selected']!=len(indices) or len(set(indices))!=len(indices):raise ValueError('Subset count/identity mismatch')
 if any(not isinstance(i,int) or i<0 or i>=selection['original_train_episodes'] for i in indices):raise ValueError('Invalid selected trajectory index')
 sha=file_sha(p['selection'])
 if t.get('selection_sha256') and sha!=t['selection_sha256']:raise ValueError('Selection SHA256 differs from the reference experiment; do not substitute a random subset')
 from bundle_statistics import validate_statistics
 validate_statistics(p['statistics'],p['vq_dir'])
 if not (Path(p['base_vlm'])/'checkpoints/latest-checkpoint.pt').is_file():raise FileNotFoundError('Base VLM latest-checkpoint.pt missing')
 if not (Path(p['vq_dir'])/'config.json').is_file() or not (Path(p['vq_dir'])/'checkpoints/model.pt').is_file():raise FileNotFoundError('VQ config/model.pt missing')
 if e['evaluation']['enabled']:
  if not Path(p['eval_python']).is_file() or not Path(p['simpler_root']).is_dir() or not Path(p['sim_assets']).is_dir():raise FileNotFoundError('SimplerEnv code/assets missing')
 versions=probe(p['train_python'],['torch','tensorflow','transformers','prismatic','vqvae','dlimp'],environment(m,m['slurm']['train_cpus']))
 if versions['torch_version']!='2.7.1+cu128' or versions['tensorflow_version']!='2.15.0':raise ValueError('Reference training environment requires torch2.7.1+cu128 and tensorflow2.15.0')
 if e['evaluation']['enabled']:probe(p['eval_python'],['torch','tensorflow','simpler_env','sapien','gymnasium','mani_skill2_real2sim'],environment(m,m['slurm']['eval_cpus']))
 return dict(status='PASS',selection_sha256=sha,selection_episodes=len(indices),**versions)

def training_config(m,e,versions,toy=False):
 t=e['training'];p=m['paths']
 c=dict(schema=1,portable_schema=1,mode='toy' if toy else 'minivla',seed=t['seed'],cpus=m['slurm']['train_cpus'],
        batch_size=t['microbatch'],grad_accum=t['global_batch']//t['microbatch'],target_steps=t['steps'],fork_step=t['decay_start'],
        learning_rate=t['learning_rate'],final_learning_rate=t['final_learning_rate'],weight_decay=t['weight_decay'],schedule='cosine-tail',
        gradient_checkpointing=t['gradient_checkpointing'],shuffle_buffer=t['shuffle_buffer'],required_gpu_name=t.get('required_gpu_name'),
        torch_version=versions['torch_version'],tensorflow_version=versions['tensorflow_version'])
 if t.get('strict_determinism'):c['strict_determinism']=True
 c['source_sha256']={f.name:file_sha(f) for f in sorted(RUNTIME.glob('*.py'))}
 if not toy:
  c.update(data_root=p['data_root'],selection=p['selection'],selection_sha256=file_sha(p['selection']),selection_episodes=t['selection_episodes'],
           dataset=t['dataset'],statistics=p['statistics'],statistics_sha256=file_sha(p['statistics']),base_vlm=p['base_vlm'],vq_dir=p['vq_dir'],
           vq_weights=str(Path(p['vq_dir'])/'checkpoints/model.pt'),vq_weights_sha256=file_sha(Path(p['vq_dir'])/'checkpoints/model.pt'),base_checkpoint_sha256=file_sha(Path(p['base_vlm'])/'checkpoints/latest-checkpoint.pt'),train_stage='vla-full-train')
 return c

def initialize(m,e,run,versions,toy=False):
 if run.exists():raise RuntimeError('Run directory already exists: '+str(run))
 run.mkdir(parents=True);(run/'logs').mkdir();(run/'model').mkdir()
 atomic_json(run/'workflow.json',dict(schema=1,machine=m,experiment=e))
 atomic_json(run/'model/run.json',dict(training=training_config(m,e,versions,toy),branch='C',automation=dict(checkpoint_every=e['training']['checkpoint_every'])))
 print('RUN_DIR',run,flush=True)
 return run

def verify_resume(run):
 c=load(run/'model/run.json')['training']
 for name,sha in c['source_sha256'].items():
  if file_sha(RUNTIME/name)!=sha:raise RuntimeError('Runtime source changed; refusing incompatible continuation: '+name)

def action(run):
 w=load(run/'workflow.json');e=w['experiment'];p=run/'model/latest.json';step=load(p)['global_step'] if p.exists() else 0
 if step<e['training']['steps']:return dict(kind='train')
 if e['validation']['enabled'] and not (run/'validation.json').exists():return dict(kind='validate')
 if e['evaluation']['enabled']:
  for task in e['evaluation'].get('tasks',TASKS):
   if not all((run/'eval'/task/f'episode-{i:04d}.json').exists() for i in range(e['evaluation']['episodes_per_task'])):
    return dict(kind='eval') if e['evaluation'].get('group_tasks') else dict(kind='eval',task=task)
 return None

def resource_args(m,kind):
 s=m['slurm'];prefix='eval' if kind=='eval' else 'train'
 return ['--nodes=1','--ntasks=1','--account='+s['account'],'--partition='+s[prefix+'_partition'],'--gres='+s[prefix+'_gres'],
         '--cpus-per-task='+str(s[prefix+'_cpus']),'--mem='+s[prefix+'_memory'],'--time='+s['walltime'],
         '--signal=B:USR1@'+str(s['save_margin_seconds'])]

def submit(run,parent=None):
 verify_resume(run);w=load(run/'workflow.json');m=w['machine']
 with exclusive_lock(run/'submission.lock'):
  old=load(run/'chain.json') if (run/'chain.json').exists() else {}
  if old.get('state')=='submission_uncertain':raise RuntimeError('Previous submission uncertain; reconcile job before retrying')
  if parent and old.get('parent')==str(parent) and old.get('state')=='submitted':return old['job_id']
  if not parent and old.get('job_id'):
   q=subprocess.run(['squeue','-h','-j',str(old['job_id']),'-o','%T'],capture_output=True,text=True,timeout=30)
   if q.returncode and not re.search('Invalid job (?:ID|id)',q.stderr):raise RuntimeError(q.stderr)
   if q.stdout.strip():raise RuntimeError('Run already has an active/queued job: '+old['job_id'])
  if (run/'PAUSE').exists():raise RuntimeError('Run is paused; use resume')
  a=action(run)
  if a is None:finish(run);atomic_json(run/'chain.json',dict(state='finished'));return
  count=old.get('jobs',0)+1
  if count>512:raise RuntimeError('Automatic job limit reached')
  plan=run/f'plan-{uuid.uuid4().hex}.json';atomic_json(plan,a)
  cmd=['sbatch','--parsable','--job-name=salt-'+a['kind'],*resource_args(m,a['kind']),'--output='+str(run/'logs/%j.log')]
  if m['slurm'].get('email'):cmd+=['--mail-user='+m['slurm']['email'],'--mail-type=BEGIN,END,FAIL']
  if parent:cmd+=['--dependency=afterok:'+str(parent),'--kill-on-invalid-dep=yes']
  # No shell interpolation of paths/account/email. Batch script receives positional args.
  cmd+=[str(ROOT/'runner/job.sh'),str(run),str(plan),sys.executable,str(Path(__file__).resolve())]
  intent=dict(state='submission_uncertain',action=a,parent=str(parent) if parent else None,jobs=count,command=cmd)
  atomic_json(run/'chain.json',intent)
  result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
  if result.returncode:atomic_json(run/'chain.json',{**intent,'state':'submission_failed','error':result.stderr});raise RuntimeError(result.stderr)
  job=result.stdout.strip().split(';')[0]
  if not job.isdigit():raise RuntimeError('Cannot parse job ID; submission requires reconciliation')
  atomic_json(run/'chain.json',{**intent,'state':'submitted','job_id':job});print('SUBMITTED',job,a,flush=True);return job

def finish(run):
 w=load(run/'workflow.json');e=w['experiment'];report=dict(state='finished',training=load(run/'model/status.json'))
 if (run/'validation.json').exists():report['validation']=load(run/'validation.json')
 if e['evaluation']['enabled']:
  tasks=[]
  for task in e['evaluation'].get('tasks',TASKS):
   rows=[load(run/'eval'/task/f'episode-{i:04d}.json') for i in range(e['evaluation']['episodes_per_task'])]
   tasks.append(dict(task=task,episodes=len(rows),successes=sum(bool(r['success']) for r in rows)))
  n=sum(t['episodes'] for t in tasks);s=sum(t['successes'] for t in tasks)
  report['evaluation']=dict(tasks=tasks,episodes=n,successes=s,success_rate=s/n)
 atomic_json(run/'summary.json',report)
 return report

def segment(run,plan):
 global STOP
 signal.signal(signal.SIGUSR1,lambda *_:globals().__setitem__('STOP',True));signal.signal(signal.SIGTERM,lambda *_:globals().__setitem__('STOP',True))
 verify_resume(run);w=load(run/'workflow.json');m=w['machine'];e=w['experiment'];a=load(plan);p=m['paths'];job=os.environ['SLURM_JOB_ID']
 if (run/'PAUSE').exists():atomic_json(run/'chain.json',dict(state='paused',job_id=job));return
 s=m['slurm'];cpus=s['eval_cpus'] if a['kind']=='eval' else s['train_cpus'];env=environment(m,cpus)
 description=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True,timeout=30)
 match=re.search(r'\bEndTime=(\S+)',description)
 if not match or match[1] in ['Unknown','N/A']:raise RuntimeError('Cannot determine job deadline')
 deadline=datetime.datetime.fromisoformat(match[1]).timestamp()-s['save_margin_seconds'];ready=run/('ready-'+job)
 if a['kind']=='train':
  if e['training'].get('strict_determinism'):
   env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED=str(e['training']['seed']))
  command=[p['train_python'],'-u',str(RUNTIME/'train_worker.py'),'--run-dir',str(run/'model'),'--stop-at-epoch',str(deadline),'--ready-file',str(ready)]
  if e.get('smoke_segment_updates'):command+=['--segment-updates',str(e['smoke_segment_updates'])]
 elif a['kind']=='validate':command=[p['train_python'],'-u',str(RUNTIME/'validate_lr5_screen.py'),'--run-dir',str(run/'model'),'--output',str(run/'validation.json')]
 else:
  v=e['evaluation'];command=[p['eval_python'],'-u',str(RUNTIME/'eval_minivla_simpler.py'),'--run-dir',str(run/'model'),'--output',str(run/'eval'),'--tasks',*([a['task']] if 'task' in a else v.get('tasks',TASKS)),
      '--episodes-per-task',str(v['episodes_per_task']),'--max-steps',str(v['max_steps']),'--seed-start',str(v['seed_start']),'--seed',str(v['seed']),
      '--video-episodes',str(v['video_episodes']),'--policy-device','cpu','--dtype','fp32']
 c=load(run/'model/run.json')['training']
 if c.get('base_checkpoint_sha256') and file_sha(Path(c['base_vlm'])/'checkpoints/latest-checkpoint.pt')!=c['base_checkpoint_sha256']:
  raise RuntimeError('Frozen base VLM checkpoint changed')
 print('ACTION',a,'SAVE_DEADLINE',deadline,flush=True)
 child=subprocess.Popen(command,env=env);forwarded=False
 try:
  while child.poll() is None:
   if a['kind']=='train' and (STOP or time.time()>=deadline or (run/'PAUSE').exists()) and not forwarded and ready.exists():
    child.send_signal(signal.SIGUSR1);forwarded=True
   try:child.wait(timeout=1)
   except subprocess.TimeoutExpired:pass
 except BaseException:child.send_signal(signal.SIGTERM);child.wait();raise
 finally:ready.unlink(missing_ok=True)
 if child.returncode:raise RuntimeError('Stage failed; automatic chain stopped: '+str(child.returncode))
 if a['kind']=='train':
  status=load(run/'model/status.json')
  if status.get('job_id')!=job or status['global_step']<=status['start_step']:raise RuntimeError('No committed training progress')
 if (run/'PAUSE').exists():atomic_json(run/'chain.json',dict(state='paused',job_id=job));return
 submit(run,parent=job)

def toy_smoke(python,output):
 """Actual CPU optimizer + TF iterator + RNG save/restore, in a fresh directory."""
 output.mkdir(parents=True,exist_ok=False)
 modules=probe(python,['torch','tensorflow','transformers'],os.environ.copy())
 e=load(ROOT/'runner/configs/bridge27575_cosine.json');e['training'].update(steps=8,decay_start=4,microbatch=2,global_batch=4,checkpoint_every=2)
 m=dict(paths={},slurm=dict(train_cpus=1));c=training_config(m,e,modules,toy=True)
 split=output/'split';whole=output/'whole'
 for run in [split,whole]:run.mkdir();atomic_json(run/'run.json',dict(training=c,branch='C',automation=dict(checkpoint_every=2)))
 env={**os.environ,'OMP_NUM_THREADS':'1','TF_CPP_MIN_LOG_LEVEL':'3'}
 commands=[(split,4),(split,8),(whole,8)]
 for i,(run,stop) in enumerate(commands):
  with (output/f'phase-{i}.log').open('w') as log:
   subprocess.run([python,str(RUNTIME/'train_worker.py'),'--run-dir',str(run),'--pause-at-step',str(stop)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
  print('SMOKE_PHASE_OK',i,flush=True)
 from tail_lr_common import read_metrics
 a=read_metrics(split);b=read_metrics(whole)
 if [r['sample_digest'] for r in a]!=[r['sample_digest'] for r in b]:raise RuntimeError('Resume changed sample order')
 err=max(abs(x['loss']-y['loss']) for x,y in zip(a,b))
 if err>1e-7:raise RuntimeError('Resume changed toy training loss: '+str(err))
 result=dict(status='PASS',updates=8,resume_step=4,max_loss_error=err,scope='CPU toy full-state resume; not a real-model GPU/render validation')
 atomic_json(output/'smoke-result.json',result);print(json.dumps(result),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','experiment','resume','pause','status','smoke','segment'])
 p.add_argument('--machine',type=Path);p.add_argument('--config',type=Path,default=ROOT/'runner/configs/bridge27575_cosine.json');p.add_argument('--run-dir',type=Path);p.add_argument('--plan',type=Path)
 p.add_argument('--python');p.add_argument('--gpu',action='store_true');p.add_argument('--dry-run',action='store_true')
 a=p.parse_args()
 if a.command=='smoke' and not a.gpu:
  output=a.run_dir or ROOT/('local-runs/smoke-'+str(time.time_ns()))
  python=a.python or (machine_config(a.machine)['paths']['train_python'] if a.machine else sys.executable)
  toy_smoke(python,output.resolve());return
 if a.command in ['status','pause','resume','segment']:
  if not a.run_dir:p.error('--run-dir is required')
  run=a.run_dir.resolve()
  if a.command=='status':
   if not (run/'workflow.json').exists():raise FileNotFoundError('Not a runner experiment: '+str(run))
   for f in ['chain.json','model/status.json','validation.json','summary.json','failure.json']:
    if (run/f).exists():print(f,(run/f).read_text())
   return
  if a.command=='pause':(run/'PAUSE').write_text('User pause\n');return
  if a.command=='segment':
   with exclusive_lock(run/'execution.lock'):
    try:segment(run,a.plan)
    except BaseException as error:atomic_json(run/'failure.json',dict(error=repr(error),job_id=os.environ.get('SLURM_JOB_ID')));raise
   return
  if (run/'PAUSE').exists():
   # Do not clear pause while an old job is active; resume after its safe save completes.
   c=load(run/'chain.json') if (run/'chain.json').exists() else {}
   if c.get('state')!='paused':raise RuntimeError('Wait until the active job commits its pause')
   (run/'PAUSE').unlink()
  if a.machine:
   w=load(run/'workflow.json');new_machine=machine_config(a.machine)
   if new_machine['paths']['data_root']!=w['machine']['paths']['data_root']:
    raise RuntimeError('TF iterator checkpoints may embed TFRecord paths; keep the original data_root available when resuming')
   versions=preflight(new_machine,w['experiment']);old_full=load(run/'model/run.json')
   new_training=training_config(new_machine,w['experiment'],versions)
   if fingerprint(new_training)!=fingerprint(old_full['training']):raise RuntimeError('Machine change also changes immutable training settings or artifact content')
   atomic_json(run/'model/run.json',{**old_full,'training':new_training});atomic_json(run/'workflow.json',{**w,'machine':new_machine})
  submit(run);return
 if not a.machine:p.error('--machine is required')
 m=machine_config(a.machine);e=load(a.config)
 if a.command=='smoke':
  e=copy.deepcopy(e);e['name']='gpu_smoke_'+str(time.time_ns());e['training'].update(steps=4,decay_start=2,microbatch=1,global_batch=2,checkpoint_every=2)
  e['validation']['enabled']=False;e['evaluation'].update(enabled=True,episodes_per_task=1,tasks=[TASKS[0]],video_episodes=1);e['smoke_segment_updates']=2
 versions=preflight(m,e)
 if a.command=='check':print(json.dumps(versions,indent=2));return
 run=(a.run_dir or Path(m['paths']['output_root'])/e['name']).resolve()
 if a.dry_run:
  print(json.dumps(dict(run_dir=str(run),training_steps=e['training']['steps'],initial_lr=e['training']['learning_rate'],final_lr=e['training']['final_learning_rate'],
      stages=['train']+(['validate'] if e['validation']['enabled'] else [])+(['eval '+t for t in e['evaluation'].get('tasks',TASKS)] if e['evaluation']['enabled'] else []),
      training_resources=resource_args(m,'train'),evaluation_resources=resource_args(m,'eval')),indent=2));return
 initialize(m,e,run,versions);submit(run)

if __name__=='__main__':
 try:main()
 except (ValueError,RuntimeError,FileNotFoundError,subprocess.CalledProcessError) as error:print('ERROR:',error,file=sys.stderr);raise SystemExit(1)
