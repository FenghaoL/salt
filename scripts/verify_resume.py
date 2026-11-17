"""CPU integration test: fresh process resume must match uninterrupted stochastic training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def command(*args):
    subprocess.run([sys.executable, *map(str,args)], check=True)


def equal(a,b):
    import torch
    import numpy as np
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def payload(folder):
    import torch
    name=json.loads((folder/'latest.json').read_text())['current']
    return torch.load(folder/'checkpoints'/name/'training.pt',map_location='cpu',weights_only=False)


def main():
    base=ROOT/'outputs/resume-tests'
    base.mkdir(exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix='equivalence-',dir=base))
    full,split=root/'continuous',root/'split'
    for path in [full,split]:
        command(ROOT/'scripts/train_chain.py','init','--run-dir',path,'--mode','toy',
                '--target-steps','6','--checkpoint-every','100','--no-auto-continue')
    command(ROOT/'scripts/train_resumable.py','--run-dir',full)
    command(ROOT/'scripts/train_resumable.py','--run-dir',split,'--test-signal-after-updates','3')
    assert json.loads((split/'status.json').read_text())['state']=='paused'
    assert json.loads((split/'status.json').read_text())['reason']=='SIGUSR1'
    command(ROOT/'scripts/train_resumable.py','--run-dir',split)
    a,b=payload(full),payload(split)
    for key in ['model','optimizer','scheduler','rng','global_step','samples_seen']:
        assert equal(a[key],b[key]), 'Resume mismatch: '+key
    metrics=[]
    for folder in [full,split]:
        rows=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
        metrics.append([{k:v for k,v in row.items() if k!='seconds'} for row in rows])
    assert equal(*metrics), 'Sample order, losses, or LR changed after resume'
    from train_resumable import build
    from resume_state import Snapshots
    next_ids=[]
    for folder in [full,split]:
        config=json.loads((folder/'run.json').read_text())['training']
        model,opt,sched,it,_micro,vq=build(config)
        store=Snapshots(folder,config,model,opt,sched,it,vq)
        store.restore()
        next_ids.append([int(next(it).numpy()) for _ in range(12)])
    assert next_ids[0]==next_ids[1], 'Future shuffle/iterator sequence did not restore'
    pointer=(split/'latest.json').read_bytes()
    old_write=store.tf_checkpoint.write
    def fail(_path):
        raise OSError('Injected interrupted checkpoint write')
    store.tf_checkpoint.write=fail
    try:
        store.save(7,28)
        raise AssertionError('Injected write should fail')
    except OSError:
        pass
    finally:
        store.tf_checkpoint.write=old_write
    assert (split/'latest.json').read_bytes()==pointer, 'Failed write damaged latest pointer'
    bad={**config,'grad_accum':99}
    broken=Snapshots(split,bad,model,opt,sched,it,vq)
    try:
        broken.restore()
        raise AssertionError('Incompatible config should fail')
    except RuntimeError as error:
        assert 'configuration differs' in str(error)
    result={'status':'PASS','directory':str(root),'model_optimizer_scheduler_rng_bitwise_equal':True,
            'loss_lr_and_sample_order_equal':True,'future_input_sequence_equal':True,
            'SIGUSR1_pause_test':True,'failed_checkpoint_keeps_previous_commit':True,
            'incompatible_config_rejected':True}
    (ROOT/'outputs/resume-equivalence-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESUME_EQUIVALENCE_PASS',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
