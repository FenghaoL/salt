"""Compare uninterrupted training with stop/resume, including optimizer tensors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
import yaml


def equal(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/vq_smoke.yaml'); p.add_argument('--out',default='artifacts/resume_verification'); a=p.parse_args()
    root=Path(a.out); root.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load(Path(a.config).read_text()); cfg['max_steps']=6; cfg['save_every']=3
    for name in ['continuous','resumed']:
        cfg['out']=str(root/name); (root/f'{name}.yaml').write_text(yaml.safe_dump(cfg))
    def run(name,steps,resume=False):
        cmd=[sys.executable,'scripts/train_tokenizer.py','--config',str(root/f'{name}.yaml'),'--max-steps',str(steps)]
        if resume: cmd+=['--resume',str(root/name/'latest.pt')]
        with (root/f'{name}-{steps}.log').open('w') as f: subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    run('continuous',6); run('resumed',3); run('resumed',6,True)
    left=torch.load(root/'continuous/latest.pt',weights_only=False,map_location='cpu'); right=torch.load(root/'resumed/latest.pt',weights_only=False,map_location='cpu')
    report={k:equal(left[k],right[k]) for k in ['tokenizer','optimizer','scheduler','step']}
    (root/'result.json').write_text(json.dumps(report,indent=2)); print(report)
    if not all(report.values()): raise AssertionError('Resume trajectory differs')


if __name__=='__main__': main()
