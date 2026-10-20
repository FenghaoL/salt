"""Manifest-based miniVLA training using the exact same split and stats as tokenizer.

Supports torchrun DDP, accumulation and complete-state resume. Full-scale
configs train vision as upstream defaults do; frozen vision is a smoke option.
"""
import argparse
from contextlib import nullcontext
import json
import io
import os
from pathlib import Path
import random
import signal
import time
import zipfile
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
import yaml
from salt_repro.data import Episodes,sha256
from salt_repro.minivla import load_base,action_prompt
from salt_repro.policy_interface import SALTActionTokenizer
from salt_repro.provenance import provenance
from train_tokenizer import rng_state,restore_rng


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--resume'); p.add_argument('--max-steps',type=int); p.add_argument('--max-seconds',type=int); p.add_argument('--out'); a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text())
    if a.max_steps: cfg['max_steps']=a.max_steps
    if a.out: cfg['out']=a.out
    rank=int(os.getenv('RANK',0)); world=int(os.getenv('WORLD_SIZE',1)); local=int(os.getenv('LOCAL_RANK',0))
    if world>1: dist.init_process_group('nccl')
    torch.cuda.set_device(local); device=torch.device(f'cuda:{local}'); torch.set_num_threads(4)
    seed=cfg['seed']+rank; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model=load_base(cfg['base'],True,cfg['freeze_vision']).to(device)
    adapter=SALTActionTokenizer(model.llm_backbone.tokenizer,cfg['tokenizer_checkpoint'])
    dataset=Episodes(cfg['data'],'train')
    # Bind tokenizer, VLA, split and action statistics. Mixed artifacts are rejected.
    token_ckpt=torch.load(cfg['tokenizer_checkpoint'],map_location='cpu',weights_only=False)
    fingerprint={name:sha256(Path(cfg['data'])/name) for name in ['manifest.jsonl','normalization.json']}
    if fingerprint!=token_ckpt['config']['data_fingerprints']: raise ValueError('Tokenizer and policy datasets/normalization differ')
    cfg['data_fingerprints']=fingerprint; cfg['tokenizer_sha256']=adapter.checkpoint_sha256
    cfg['base_config_sha256']=sha256(Path(cfg['base'])/'config.json')
    implementation=provenance('scripts/train_policy.py')
    params=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.LambdaLR(optim,lambda _:1.)
    batch=cfg['batch_size']; accum=cfg['accumulation_steps']
    if batch*accum*world!=cfg['global_batch_size']: raise ValueError('Invalid global batch for this world size')
    out=Path(cfg['out']); out.mkdir(parents=True,exist_ok=True); start=0
    if a.resume:
        ckpt=torch.load(a.resume,map_location='cpu',weights_only=False)
        if 'implementation' in ckpt and ckpt['implementation']!=implementation: raise ValueError('Resume implementation/runtime changed; use a new run')
        ignored={'max_steps','out','save_every','log_every'}
        if {k:v for k,v in cfg.items() if k not in ignored}!={k:v for k,v in ckpt['config'].items() if k not in ignored} or ckpt['world_size']!=world: raise ValueError('Resume experiment definition differs')
        for key in ckpt['model']: getattr(model,key).load_state_dict(ckpt['model'][key])
        optim.load_state_dict(ckpt['optimizer']); sched.load_state_dict(ckpt['scheduler']); start=ckpt['step']; restore_rng(ckpt['rng'][rank])
    elif (out/'latest.pt').exists(): raise FileExistsError('Existing run: use --resume or a new output')
    else: torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if rank==0: (out/'config.json').write_text(json.dumps(cfg,indent=2))
    # Native vision features stop at the penultimate block. Those final-block
    # parameters are unused and must be recognized by DDP in full vision training.
    wrapped=DDP(model,device_ids=[local],find_unused_parameters=not cfg['freeze_vision']) if world>1 else model
    tokenizer=model.llm_backbone.tokenizer; transform=model.vision_backbone.get_image_transform()
    stop=False
    def stopping(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stopping); signal.signal(signal.SIGINT,stopping)
    began=time.monotonic()
    def save(step):
        states=[None]*world
        if world>1: dist.all_gather_object(states,rng_state())
        else: states=[rng_state()]
        if rank==0:
            keys=['projector','llm_backbone']+([] if cfg['freeze_vision'] else ['vision_backbone'])
            payload=dict(model={k:getattr(model,k).state_dict() for k in keys},optimizer=optim.state_dict(),scheduler=sched.state_dict(),rng=states,step=step,world_size=world,config=cfg,normalization=dataset.stats,implementation=implementation)
            torch.save(payload,out/'latest.pt.partial'); (out/'latest.pt.partial').replace(out/'latest.pt')
    for step in range(start,cfg['max_steps']):
        wrapped.train()
        if cfg['freeze_vision']: model.vision_backbone.eval()
        optim.zero_grad(set_to_none=True); tick=time.monotonic(); metric=0.
        for micro in range(accum):
            inputs=[]; targets=[]; images=[]
            for idx in torch.randint(len(dataset),(batch,)).tolist():
                row=dataset.rows[idx]; actions=dataset.actions[idx]; t=int(torch.randint(len(actions),(1,)))
                chunk=actions[np.minimum(np.arange(t,t+8),len(actions)-1)]
                answer=adapter(chunk)
                builder=model.get_prompt_builder(); builder.add_turn(role='human',message=f"What action should the robot take to {row['instruction'].lower()}?"); builder.add_turn(role='gpt',message=answer)
                ids=tokenizer(builder.get_prompt(),add_special_tokens=True).input_ids
                labels=[x if adapter.tokenizer_len-adapter.n_bins<=x<adapter.tokenizer_len else -100 for x in ids]
                if sum(x!=-100 for x in labels)!=7: raise ValueError('Action target must contain exactly seven residual-group symbols')
                inputs.append(torch.tensor(ids)); targets.append(torch.tensor(labels))
                if 'image_archive' in row:
                    with zipfile.ZipFile(Path(cfg['data'])/row['image_archive']) as archive:
                        image=Image.open(io.BytesIO(archive.read(f'{t:04d}.jpg'))).convert('RGB')
                else: image=Image.open(Path(cfg['data'])/row['image_dir']/f'{t:04d}.jpg').convert('RGB')
                images.append(transform(image))
            length=max(map(len,inputs))
            ids=torch.stack([F.pad(x,(0,length-len(x)),value=tokenizer.pad_token_id) for x in inputs]).to(device)
            labels=torch.stack([F.pad(x,(0,length-len(x)),value=-100) for x in targets]).to(device)
            pix={k:torch.stack([x[k] for x in images]).to(device) for k in images[0]}
            mask=torch.stack([torch.arange(length)<len(x) for x in inputs]).to(device)
            sync=wrapped.no_sync() if world>1 and micro<accum-1 else nullcontext()
            with sync:
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=wrapped(input_ids=ids,attention_mask=mask,pixel_values=pix,labels=labels,use_cache=False).loss
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite policy loss')
                (loss/accum).backward()
            metric+=loss.item()/accum
        torch.nn.utils.clip_grad_norm_(params,1.); optim.step(); sched.step()
        if rank==0 and ((step+1)%cfg['log_every']==0 or step==start):
            row=dict(step=step+1,action_cross_entropy=metric,seconds_per_step=time.monotonic()-tick,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps(row),flush=True)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        flag=torch.tensor(int(stop or (a.max_seconds is not None and time.monotonic()-began>a.max_seconds)),device=device)
        if world>1: dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if (step+1)%cfg['save_every']==0 or step+1==cfg['max_steps'] or flag.item(): save(step+1)
        if flag.item(): break
    if world>1: dist.destroy_process_group()


if __name__=='__main__': main()
