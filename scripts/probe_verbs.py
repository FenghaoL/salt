"""Episode-level nested CV token-ID/continuous probes with a matched Transformer.

Default uses only tokenizer-unseen episodes. `--scope all` is a descriptive
paper-style diagnostic and explicitly reports representation-training overlap.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold,train_test_split
from salt_repro.data import Episodes,sha256
from salt_repro.model import RVQTokenizer,sinusoidal


class Probe(nn.Module):
    def __init__(self,classes,codes=256,groups=7,native=False):
        super().__init__(); self.native=native
        self.embedding=nn.Linear(7,128) if native else nn.Embedding(codes,128)
        self.group=nn.Embedding(groups,128); self.cls=nn.Parameter(torch.randn(1,1,128)*.02)
        layer=nn.TransformerEncoderLayer(128,8,512,.1,batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,classes))
    def forward(self,seqs):
        values=[]
        for seq in seqs:
            if self.native: x=self.embedding(seq)
            else:
                x=(self.embedding(seq)+self.group(torch.arange(seq.shape[-1],device=seq.device))).flatten(0,1)
            values.append(x+sinusoidal(len(x),128,x.device))
        n=max(map(len,values)); mask=torch.stack([torch.arange(n,device=x.device)>=len(v) for v in values])
        x=torch.stack([F.pad(v,(0,0,0,n-len(v))) for v in values]); cls=self.cls.expand(len(x),-1,-1)
        mask=F.pad(mask,(1,0),value=False)
        return self.head(self.transformer(torch.cat([cls,x],1),src_key_padding_mask=mask)[:,0])


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--data',required=True); p.add_argument('--out',required=True)
    p.add_argument('--scope',choices=['val','all'],default='val'); p.add_argument('--native',action='store_true'); p.add_argument('--folds',type=int,default=5); p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=15); a=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_num_threads(4)
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False); tok=RVQTokenizer(**ckpt['config']['model']).to(device).eval(); tok.load_state_dict(ckpt['tokenizer'])
    for name,digest in ckpt['config']['data_fingerprints'].items():
        if sha256(Path(a.data)/name)!=digest: raise ValueError('Probe dataset/normalization differs from tokenizer manifest; unseen-episode claims would be invalid')
    seqs=[]; verbs=[]; episode_ids=[]
    with torch.no_grad():
        for split in (['val'] if a.scope=='val' else ['train','val']):
            ds=Episodes(a.data,split)
            for i,row in enumerate(ds.rows):
                if a.native: seq=torch.from_numpy(ds.actions[i]).to(device)
                else:
                    x,_,_,_=ds.batch([i],device); _,_,seq,_=tok(x)
                seqs.append(seq); verbs.append(row['verb']); episode_ids.append(row['episode_id'])
    counts=Counter(verbs); keep={v for v,n in counts.items() if n>=max(10,a.folds*2)}
    selection=[i for i,v in enumerate(verbs) if v in keep]
    if len(keep)<2: raise ValueError('Need >=2 sufficiently represented verbs; download more data')
    names=sorted(keep); seqs=[seqs[i] for i in selection]; labels=np.array([names.index(verbs[i]) for i in selection]); episode_ids=[episode_ids[i] for i in selection]
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); predictions=np.zeros((len(labels),len(names))); folds=[]
    prior=np.bincount(labels)/len(labels); entropy=float(-(prior*np.log2(prior)).sum())
    cv=StratifiedKFold(a.folds,shuffle=True,random_state=42)
    for fold,(trainval,test) in enumerate(cv.split(labels,labels)):
        train,dev=train_test_split(trainval,test_size=.2,random_state=42,stratify=labels[trainval])
        torch.manual_seed(42+fold); rng=np.random.default_rng(42+fold)
        model=Probe(len(names),tok.config['codes'],tok.config['groups'],a.native).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-2)
        scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,total_steps=a.epochs*((len(train)+31)//32))
        best=float('inf'); best_state=None; wait=0
        def evaluate(indices):
            output=[]; model.eval()
            with torch.no_grad():
                for i in range(0,len(indices),32): output.append(model([seqs[j] for j in indices[i:i+32]]).float().cpu())
            return torch.cat(output)
        for epoch in range(a.epochs):
            model.train()
            order=rng.permutation(train)
            for i in range(0,len(order),32):
                idx=order[i:i+32]; opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model([seqs[j] for j in idx]),torch.tensor(labels[idx],device=device)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); scheduler.step()
            devloss=F.cross_entropy(evaluate(dev),torch.tensor(labels[dev])).item()
            if devloss<best:
                best=devloss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
            else: wait+=1
            if wait>=a.patience: break
        model.load_state_dict(best_state); logits=evaluate(test); probs=logits.softmax(-1).numpy(); predictions[test]=probs
        cross_entropy=float(-np.log2(np.maximum(probs[np.arange(len(test)),labels[test]],1e-30)).mean())
        folds.append(dict(fold=fold,train=len(train),selection_dev=len(dev),test=len(test),epochs=epoch+1,cross_entropy_bits=cross_entropy,mi_lower_bound_bits=entropy-cross_entropy,macro_f1=f1_score(labels[test],probs.argmax(-1),average='macro',zero_division=0)))
        (root/f'fold-{fold}.json').write_text(json.dumps(dict(train=[episode_ids[i] for i in train],dev=[episode_ids[i] for i in dev],test=[episode_ids[i] for i in test]),indent=2))
        print(folds[-1],flush=True)
    pred=predictions.argmax(-1)
    report=dict(scope=a.scope,representation_training_overlap=a.scope=='all',input='continuous' if a.native else 'token_ids',episodes=len(labels),verbs=names,excluded_verbs={v:n for v,n in counts.items() if v not in keep},macro_f1=f1_score(labels,pred,average='macro',zero_division=0),accuracy=accuracy_score(labels,pred),balanced_accuracy=balanced_accuracy_score(labels,pred),folds=folds,warning='Nested early-stopping split differs from paper; negative MI lower bounds must not be clipped')
    (root/'metrics.json').write_text(json.dumps(report,indent=2)); np.savez(root/'heldout_predictions.npz',labels=labels,probabilities=predictions,episode_ids=np.asarray(episode_ids)); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
