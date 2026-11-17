"""Finite sequential Slurm workflow: common prefix, then four controlled LR tails."""
import argparse,datetime,json,os,re,signal,subprocess,sys,time,uuid
from pathlib import Path
from resume_state import atomic_json,exclusive_lock,file_sha,fingerprint
from tail_lr_common import BRANCHES,archive,fork_run,read_metrics,audit_samples
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs')
SOURCES=['train_tail_lr_worker.py','tail_lr_common.py','tail_lr_experiment.py','resume_state.py',
         'bridge27575_stream.py','libero_step_timing.py','validate_lr5_screen.py','validate_bridge_val.py','eval_minivla_simpler.py']
STOP=False

def notice(*_):
    global STOP
    STOP=True

def init(root,toy=False):
    root=root.resolve()
    if root.exists():raise RuntimeError('Experiment directory already exists')
    if toy:
        import importlib.metadata as metadata
        train=dict(schema=1,mode='toy',seed=7,cpus=2,batch_size=2,grad_accum=2,target_steps=10,
                   fork_step=4,learning_rate=.001,weight_decay=.01,schedule='tail-experiment',
                   gradient_checkpointing=False,shuffle_buffer=4096,torch_version=metadata.version('torch'),
                   tensorflow_version=metadata.version('tensorflow'))
        milestones=[6,8,10]
    else:
        train=json.loads((BASE/'bridge6400_vq_minivla_15k/run.json').read_text())['training']
        train.update(fork_step=10000,schedule='tail-experiment',learning_rate=2e-5,target_steps=15000)
        assert train['cpus']==2 and train['batch_size']*train['grad_accum']==128
        selection=Path(train['selection']);verification=json.loads((ROOT/'outputs/bridge6400-validation.json').read_text())
        assert verification['status']=='PASS' and verification['selection_sha256']==file_sha(selection)
        for key,digest in [('statistics','statistics_sha256'),('vq_weights','vq_weights_sha256'),('selection','selection_sha256')]:
            assert file_sha(train[key])==train[digest],key
        milestones=[12000,13500,15000]
    train['source_sha256']={name:file_sha(ROOT/'scripts'/name) for name in SOURCES}
    spec=dict(schema=1,training=train,milestones=milestones,branches=BRANCHES,
              slurm=dict(account='cse595f26_class',partition='standard' if toy else 'gpu-rtx6000',
                         memory='4G' if toy else '32G',cpus=2,walltime='04:00:00',stop_before=600),
              checkpoint_every=2 if toy else 500,max_jobs=512)
    root.mkdir(parents=True);(root/'logs').mkdir()
    atomic_json(root/'experiment.json',spec)
    prefix=root/'prefix';prefix.mkdir()
    atomic_json(prefix/'run.json',dict(training=train,branch='prefix',experiment_root=str(root),automation=dict(checkpoint_every=spec['checkpoint_every'])))
    print('INITIALIZED',root,flush=True)
    print(json.dumps(spec,indent=2),flush=True)

def verify_sources(spec):
    for name,digest in spec['training']['source_sha256'].items():
        if file_sha(ROOT/'scripts'/name)!=digest:raise RuntimeError('Experiment source changed: '+name)

def latest_step(run):
    p=run/'latest.json'
    return json.loads(p.read_text())['global_step'] if p.exists() else 0

def next_action(root):
    spec=json.loads((root/'experiment.json').read_text());fork=spec['training']['fork_step'];prefix=root/'prefix'
    if latest_step(prefix)<fork:return dict(kind='train',branch='prefix',stop=fork)
    archive(prefix,fork)
    for branch in BRANCHES:
        run=root/f'branch_{branch}';fork_run(prefix,run,branch)
        step=latest_step(run)
        for milestone in spec['milestones']:
            if step<milestone:return dict(kind='train',branch=branch,stop=milestone)
            result=run/f'validation-step-{milestone:08d}.json'
            if not result.exists():
                snapshot=archive(run,milestone)
                return dict(kind='validate',branch=branch,stop=milestone,snapshot=str(snapshot),output=str(result))
        audit_samples(root,branch)
    return None

def summarize(root):
    spec=json.loads((root/'experiment.json').read_text());report={'state':'running','branches':{}}
    reference_sha=None
    for b in BRANCHES:
        run=root/f'branch_{b}';records=read_metrics(run);vals=[]
        for step in spec['milestones']:
            p=run/f'validation-step-{step:08d}.json'
            if p.exists():
                result=json.loads(p.read_text())
                if reference_sha is None:reference_sha=result['sample_sha256']
                if result['sample_sha256']!=reference_sha:raise RuntimeError('Validation samples changed')
                vals.append(result)
        report['branches'][b]=dict(step=latest_step(run),last100_training_loss=sum(r['loss'] for r in records[-100:])/len(records[-100:]) if records else None,validation=vals)
    report['validation_sample_sha256']=reference_sha
    if all(v['step']==spec['training']['target_steps'] and len(v['validation'])==len(spec['milestones']) for v in report['branches'].values()):
        report['state']='finished'
        report['sample_order_checks']={b:audit_samples(root,b) for b in BRANCHES}
    atomic_json(root/'summary.json',report)
    lines=['# Bridge6400 tail learning-rate experiment','','| Branch | Step | Last100 train CE | Final available validation CE | Action token accuracy |','|---|---:|---:|---:|---:|']
    for b,v in report['branches'].items():
        val=v['validation'][-1] if v['validation'] else {}
        lines.append(f"| {b} | {v['step']} | {v['last100_training_loss']} | {val.get('cross_entropy')} | {val.get('action_token_accuracy')} |")
    lines+=['','A: constant2e-5; B: constant1e-5; C: cosine2e-5 to1e-5; D: linear2e-5 to1e-5.','Same prefix checkpoint and post-fork sample order. Validation is a fixed subset, not simulation success.']
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    return report

def submit(root,parent=None):
    spec=json.loads((root/'experiment.json').read_text());verify_sources(spec)
    with exclusive_lock(root/'submission.lock'):
        old=json.loads((root/'chain.json').read_text()) if (root/'chain.json').exists() else {}
        if old.get('state')=='submission_uncertain':raise RuntimeError('Uncertain submission; reconcile before retrying')
        if parent and old.get('parent')==str(parent) and old.get('state')=='submitted':return old['job_id']
        if not parent and old.get('job_id'):
            q=subprocess.run(['squeue','-h','-j',old['job_id'],'-o','%T'],text=True,capture_output=True,timeout=30)
            if q.returncode and not re.search('Invalid job (?:ID|id)',q.stderr):raise RuntimeError(q.stderr)
            if q.stdout.strip():raise RuntimeError('Experiment already active: '+old['job_id'])
        if (root/'PAUSE').exists():raise RuntimeError('Experiment paused; use resume')
        action=next_action(root)
        if action is None:
            summarize(root);atomic_json(root/'chain.json',dict(state='finished'));print('EXPERIMENT_FINISHED',flush=True);return
        count=old.get('submitted_jobs',0)+1
        if count>spec['max_jobs']:raise RuntimeError('Job count bound reached')
        token=uuid.uuid4().hex;plan=root/f'jobplan-{token}.json';atomic_json(plan,action)
        s=spec['slurm']
        cmd=['sbatch','--parsable','--job-name=tail-lr-'+action['branch']+'-'+action['kind'],
             '--account='+s['account'],'--partition='+s['partition'],'--time='+s['walltime'],
             '--cpus-per-task='+str(s['cpus']),'--mem='+s['memory'],
             '--signal=B:USR1@'+str(s['stop_before']),'--output='+str(root/'logs/%j.log')]
        if spec['training']['mode']!='toy':cmd+=['--gres=gpu:rtx_pro_6000_blackwell:1']
        if parent:cmd+=['--dependency=afterok:'+str(parent),'--kill-on-invalid-dep=yes']
        cmd += [str(ROOT/'scripts/tail_lr_experiment.sbatch'),str(root),str(plan)]
        intent=dict(state='submission_uncertain',parent=str(parent) if parent else None,action=action,command=cmd,submitted_jobs=count)
        atomic_json(root/'chain.json',intent)
        result=subprocess.run(cmd,text=True,capture_output=True,timeout=60)
        if result.returncode:
            atomic_json(root/'chain.json',{**intent,'state':'submission_failed','error':result.stderr});raise RuntimeError(result.stderr)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Cannot parse job ID; reconcile before retrying')
        atomic_json(root/'chain.json',{**intent,'state':'submitted','job_id':job})
        print('SUBMITTED',job,json.dumps(action),flush=True);return job

def segment(root,plan):
    global STOP
    signal.signal(signal.SIGUSR1,notice);signal.signal(signal.SIGTERM,notice)
    spec=json.loads((root/'experiment.json').read_text());verify_sources(spec)
    action=json.loads(plan.read_text());job=os.environ['SLURM_JOB_ID']
    run=root/('prefix' if action['branch']=='prefix' else 'branch_'+action['branch'])
    if (root/'PAUSE').exists():
        atomic_json(root/'chain.json',dict(state='paused',job_id=job));return
    description=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True,timeout=30)
    match=re.search(r'\bEndTime=(\S+)',description)
    if not match or match[1] in ['Unknown','N/A']:raise RuntimeError('Cannot determine job deadline')
    stop_at=datetime.datetime.fromisoformat(match[1]).timestamp()-spec['slurm']['stop_before']
    print('ACTION',json.dumps(action),'SAVE_DEADLINE_EPOCH',stop_at,'margin',spec['slurm']['stop_before'],flush=True)
    ready=root/('signal-ready-'+job)
    if action['kind']=='train':
        command=[sys.executable,'-u',str(ROOT/'scripts/train_tail_lr_worker.py'),'--run-dir',str(run),
                 '--pause-at-step',str(action['stop']),'--stop-at-epoch',str(stop_at),'--ready-file',str(ready)]
    else:
        command=[sys.executable,'-u',str(ROOT/'scripts/validate_lr5_screen.py'),'--run-dir',action['snapshot'],'--output',action['output']]
    child=subprocess.Popen(command);forwarded=False
    try:
        while child.poll() is None:
            if action['kind']=='train' and (STOP or time.time()>=stop_at or (root/'PAUSE').exists()) and not forwarded and ready.exists():
                child.send_signal(signal.SIGUSR1);forwarded=True;print('FORWARDED_SAVE_SIGNAL',flush=True)
            try:child.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
    except BaseException:
        child.send_signal(signal.SIGTERM);child.wait();raise
    finally:ready.unlink(missing_ok=True)
    if child.returncode:raise RuntimeError('Child failed; chain stopped: '+str(child.returncode))
    if action['kind']=='train':
        status=json.loads((run/'status.json').read_text())
        if status.get('job_id')!=job or status['global_step']<=status['start_step']:raise RuntimeError('No committed training progress')
        if status['global_step']==action['stop']:archive(run,action['stop'])
    summarize(root)
    if (root/'PAUSE').exists():atomic_json(root/'chain.json',dict(state='paused',job_id=job));return
    submit(root,parent=job)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['init','start','resume','pause','status','segment','summary']);p.add_argument('--root',type=Path,required=True);p.add_argument('--toy',action='store_true');p.add_argument('--plan',type=Path);a=p.parse_args();root=a.root.resolve()
    if a.command=='init':init(root,a.toy)
    elif a.command=='pause':(root/'PAUSE').write_text('User pause requested\n')
    elif a.command in ['start','resume']:
        if a.command=='resume':
            # Check active job before clearing pause inside submit's duplicate guard.
            if (root/'PAUSE').exists():raise RuntimeError('Remove PAUSE only after confirming no active job, then start')
        submit(root)
    elif a.command=='segment':
        with exclusive_lock(root/'execution.lock'):
            try:segment(root,a.plan)
            except BaseException as error:
                atomic_json(root/'failure.json',dict(error=repr(error),job_id=os.environ.get('SLURM_JOB_ID')));raise
    elif a.command=='summary':print(json.dumps(summarize(root),indent=2))
    else:
        for name in ['chain.json','summary.json','failure.json']:
            f=root/name
            if f.exists():print(name,f.read_text())

if __name__=='__main__':main()
