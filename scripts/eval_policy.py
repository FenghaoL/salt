"""Paired-seed WidowX rollouts with complete 8-step chunks and Wilson intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import imageio.v2 as imageio
from salt_repro.data import sha256
from salt_repro.minivla import load_base,predict_chunk
from salt_repro.policy_interface import SALTActionTokenizer,ActionChunkQueue,simulator_action
from smoke_sim import TASKS


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--tokenizer-checkpoint',required=True)
    p.add_argument('--out',required=True); p.add_argument('--trials',type=int,default=24); p.add_argument('--max-steps',type=int,default=150); p.add_argument('--tasks',nargs='+',default=TASKS); p.add_argument('--seed-start',type=int,default=1000)
    a=p.parse_args(); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ckpt['config']['tokenizer_sha256']!=sha256(a.tokenizer_checkpoint): raise ValueError('Tokenizer does not match policy')
    model=load_base(ckpt['config']['base']).cuda().eval()
    for k,v in ckpt['model'].items(): getattr(model,k).load_state_dict(v)
    adapter=SALTActionTokenizer(model.llm_backbone.tokenizer,a.tokenizer_checkpoint)
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    results=[]
    for task in a.tasks:
        env=simpler_env.make(task)
        for seed in range(a.seed_start,a.seed_start+a.trials):
            obs,_=env.reset(seed=seed); queue=ActionChunkQueue(); frames=[]; success=False
            instruction=env.get_language_instruction()
            for step in range(a.max_steps):
                image=get_image_from_maniskill2_obs_dict(env,obs); frames.append(image)
                # Match upstream Bridge preprocessing via TensorFlow Lanczos when available.
                # PIL alternative is recorded as a deviation in the output metadata.
                pil=Image.fromarray(image).resize((128,128),Image.Resampling.LANCZOS).resize((224,224),Image.Resampling.LANCZOS)
                action=queue.step(lambda:predict_chunk(model,adapter,pil,instruction))
                obs,_,terminated,truncated,info=env.step(simulator_action(action))
                success=success or bool(info.get('success',False))
                if terminated or truncated: break
            imageio.mimsave(root/f'{task}-{seed}.mp4',frames,fps=5)
            results.append(dict(task=task,seed=seed,success=success,steps=step+1))
            (root/'episodes.json').write_text(json.dumps(results,indent=2)); print(results[-1],flush=True)
        env.close()
    n=len(results); k=sum(r['success'] for r in results); z=1.96; phat=k/n; den=1+z*z/n
    center=(phat+z*z/(2*n))/den; half=z*((phat*(1-phat)/n+z*z/(4*n*n))**.5)/den
    summary=dict(episodes=n,successes=k,success_rate=phat,wilson95=[center-half,center+half],per_task={t:sum(r['success'] for r in results if r['task']==t)/a.trials for t in a.tasks},policy_sha256=sha256(a.checkpoint),tokenizer_sha256=sha256(a.tokenizer_checkpoint),image_preprocessing='PIL Lanczos 128 -> 224; differs from upstream TF JPEG/Lanczos',action_horizon=8,seed_start=a.seed_start,trials_per_task=a.trials)
    (root/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
