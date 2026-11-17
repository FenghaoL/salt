"""Pure helpers for the shared-prefix learning-rate experiment."""
import json,math,os,shutil,uuid
from pathlib import Path
from resume_state import atomic_json,fingerprint
BRANCHES=['A','B','C','D']

def multiplier(completed,branch,config):
    start=config['fork_step'];end=config['target_steps']
    if branch in ['prefix','A'] or completed < start:return 1.0
    floor=config.get('final_learning_rate',config['learning_rate']*.5)/config['learning_rate']
    if branch=='B':return floor
    progress=min(1.,max(0.,(completed-start)/max(1,end-start-1)))
    if branch=='C':return floor+(1-floor)*.5*(1+math.cos(math.pi*progress))
    if branch=='D':return 1-(1-floor)*progress
    raise ValueError('Unknown branch: '+branch)

def apply_restored_lr(optimizer,scheduler,completed,branch,config):
    # Keep AdamW moments, scheduler epoch and RNG; replace only the next update LR.
    assert scheduler.last_epoch==completed,(scheduler.last_epoch,completed)
    for group,base in zip(optimizer.param_groups,scheduler.base_lrs):
        group['lr']=base*multiplier(completed,branch,config)
    scheduler._last_lr=[g['lr'] for g in optimizer.param_groups]

def archive(run,step):
    run=Path(run);latest=json.loads((run/'latest.json').read_text())
    dest=run/'milestones'/f'step-{step:08d}'
    if dest.exists():
        assert json.loads((dest/'latest.json').read_text())['global_step']==step
        return dest
    if latest['global_step']!=step:raise RuntimeError('Cannot archive unavailable checkpoint')
    name=latest['current'];tmp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
    (tmp/'checkpoints').mkdir(parents=True)
    shutil.copytree(run/'checkpoints'/name,tmp/'checkpoints'/name,copy_function=os.link)
    for filename in ['run.json','status.json']:atomic_json(tmp/filename,json.loads((run/filename).read_text()))
    atomic_json(tmp/'latest.json',{**latest,'history':[name]})
    os.replace(tmp,dest)
    return dest

def fork_run(prefix,dest,branch):
    prefix=Path(prefix);dest=Path(dest);full=json.loads((prefix/'run.json').read_text())
    latest=json.loads((prefix/'latest.json').read_text());name=latest['current']
    if latest['global_step']!=full['training']['fork_step']:raise RuntimeError('Wrong fork step')
    if dest.exists():
        existing=json.loads((dest/'run.json').read_text())
        assert existing['branch']==branch and existing['training']==full['training']
        assert json.loads((dest/'fork-provenance.json').read_text())['checkpoint']==name
        return
    tmp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp');(tmp/'checkpoints').mkdir(parents=True)
    shutil.copytree(prefix/'checkpoints'/name,tmp/'checkpoints'/name,copy_function=os.link)
    atomic_json(tmp/'run.json',{**full,'branch':branch})
    atomic_json(tmp/'latest.json',{**latest,'history':[name]})
    atomic_json(tmp/'fork-provenance.json',dict(checkpoint=name,source=str(prefix),step=latest['global_step'],fingerprint=latest['fingerprint'],only_runtime_difference='branch learning-rate strategy'))
    atomic_json(tmp/'status.json',dict(state='ready',global_step=latest['global_step']))
    os.replace(tmp,dest)

def read_metrics(run):
    p=Path(run)/'metrics.jsonl'
    if not p.exists():return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def audit_samples(root,branch):
    root=Path(root);reference={r['step']:r['sample_digest'] for r in read_metrics(root/'branch_A')}
    rows=read_metrics(root/f'branch_{branch}')
    errors=[r['step'] for r in rows if reference.get(r['step'])!=r['sample_digest']]
    if errors:raise RuntimeError('Branch sample order differs from A: '+str(errors[:10]))
    return dict(compared_updates=len(rows),all_match=True)
