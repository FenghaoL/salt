"""Single GPU or torchrun DDP; atomic complete-state checkpoints at update boundaries."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml
from salt_repro.data import Episodes, sha256
from salt_repro.model import RVQTokenizer, FrozenLMAlignment, SALTObjective
from salt_repro.provenance import provenance


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['cpu'])
    if s['cuda'] is not None: torch.cuda.set_rng_state(s['cuda'])


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--resume'); p.add_argument('--max-steps',type=int)
    p.add_argument('--max-seconds',type=int); p.add_argument('--out'); a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text())
    if a.max_steps is not None: cfg['max_steps']=a.max_steps
    if a.out: cfg['out']=a.out
    world=int(os.environ.get('WORLD_SIZE',1)); rank=int(os.environ.get('RANK',0)); local=int(os.environ.get('LOCAL_RANK',0))
    if world>1: dist.init_process_group('nccl')
    device=torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda': torch.cuda.set_device(device)
    torch.set_num_threads(4)
    seed=cfg['seed']+rank; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # Matching initial model weights across paired VQ/SALT configs; LM loaded AFTER RVQ.
    tokenizer=RVQTokenizer(**cfg['model']).to(device)
    align=FrozenLMAlignment(cfg['alignment_model'],cfg.get('alignment_revision'),cfg.get('prompt','Describe the robot action: ')).to(device) if cfg['alignment_weight']>0 else None
    objective=SALTObjective(tokenizer,align,cfg['alignment_weight']).to(device)
    train=Episodes(cfg['data'],'train',cfg['model']['horizon']); val=Episodes(cfg['data'],'val',cfg['model']['horizon'])
    fingerprints={name:sha256(Path(cfg['data'])/name) for name in ['manifest.jsonl','normalization.json']}
    cfg['data_fingerprints']=fingerprints
    implementation=provenance('scripts/train_tokenizer.py')
    batch=cfg['batch_size']; accum=cfg['accumulation_steps']
    effective=world*batch*accum
    if cfg.get('global_batch_size',effective)!=effective: raise ValueError(f'global batch mismatch: {world}*{batch}*{accum}={effective}')
    params=[p for p in objective.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg.get('weight_decay',.0001))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step: min(1.,(step+1)/max(1,cfg.get('warmup_steps',0))))
    out=Path(cfg['out']); out.mkdir(parents=True,exist_ok=True)
    start_step=0
    if a.resume:
        ckpt=torch.load(a.resume,map_location='cpu',weights_only=False)
        if 'implementation' in ckpt and ckpt['implementation']!=implementation: raise ValueError('Resume implementation/runtime changed; use a new run')
        # Changing only run length/output is allowed. Changes to experimental definition fail closed.
        ignored={'out','max_steps','save_every','log_every'}
        old={k:v for k,v in ckpt['config'].items() if k not in ignored}; new={k:v for k,v in cfg.items() if k not in ignored}
        if old!=new or ckpt['world_size']!=world: raise ValueError('Resume config/data/world size differs; start a new experiment')
        tokenizer.load_state_dict(ckpt['tokenizer']); optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler'])
        start_step=ckpt['step']; restore_rng(ckpt['rng'][rank])
    elif (out/'latest.pt').exists(): raise FileExistsError('Existing run: use --resume or a new --out')
    else:
        # Pair VQ/SALT on the exact same sampled episode stream despite LM initialization.
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if rank==0:
        (out/'config.json').write_text(json.dumps(cfg,indent=2)); (out/'normalization.json').write_text(json.dumps(train.stats,indent=2))
    wrapped=DDP(objective,device_ids=[local],broadcast_buffers=False) if world>1 else objective
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGINT,request_stop)
    begin=time.monotonic()

    def save(step):
        states=[None]*world
        if world>1: dist.all_gather_object(states,rng_state())
        else: states=[rng_state()]
        if rank==0:
            payload=dict(step=step,world_size=world,config=cfg,tokenizer=tokenizer.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=states,normalization=train.stats,implementation=implementation)
            temp=out/'latest.pt.partial'; torch.save(payload,temp); temp.replace(out/'latest.pt')

    if start_step>=cfg['max_steps']:
        if rank==0: print('Requested optimizer step already reached',flush=True)
        if world>1: dist.destroy_process_group()
        return
    for step in range(start_step,cfg['max_steps']):
        wrapped.train(); optimizer.zero_grad(set_to_none=True); metrics={}
        tick=time.monotonic()
        for micro in range(accum):
            indices=torch.randint(len(train),(batch,)).tolist()
            values=train.batch(indices,device)
            sync=wrapped.no_sync() if world>1 and micro<accum-1 else nullcontext()
            with sync:
                loss,m=wrapped(*values)
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite training objective')
                (loss/accum).backward()
            for k,v in m.items(): metrics[k]=metrics.get(k,0.)+v.item()/accum
        grad=torch.nn.utils.clip_grad_norm_(params,cfg.get('max_grad_norm',1.))
        if not torch.isfinite(grad): raise FloatingPointError('Non-finite gradient')
        optimizer.step(); scheduler.step()
        elapsed=time.monotonic()-tick
        if rank==0 and ((step+1)%cfg.get('log_every',10)==0 or step==start_step):
            row=dict(step=step+1,seconds_per_step=elapsed,**metrics,gradient_norm=float(grad),peak_gpu_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0,global_batch_size=effective)
            print(json.dumps(row),flush=True)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        limit=stop or (a.max_seconds is not None and time.monotonic()-begin>a.max_seconds)
        flag=torch.tensor(int(limit),device=device)
        if world>1: dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if (step+1)%cfg['save_every']==0 or step+1==cfg['max_steps'] or flag.item(): save(step+1)
        if flag.item(): break
    # Held-out action L1; masks exclude padded tails. No training metric is called validation.
    tokenizer.eval(); numerator=denominator=0.
    with torch.no_grad():
        for i in range(0,len(val),batch):
            actions,mask,_,_=val.batch(list(range(i,min(i+batch,len(val)))),device)
            recon,_,_,_=tokenizer(actions)
            numerator+=((recon-actions).abs()*mask[...,None]).sum().item(); denominator+=mask.sum().item()*7
    if rank==0:
        result=dict(optimizer_step=step+1,heldout_reconstruction_l1=numerator/denominator,validation_episodes=len(val),elapsed_seconds=time.monotonic()-begin,status='smoke' if 'smoke' in str(out) else 'independent_reimplementation')
        (out/'evaluation.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
    if world>1: dist.destroy_process_group()


if __name__=='__main__': main()
