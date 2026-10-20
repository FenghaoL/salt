"""Held-out reconstruction, per-group usage, and train/heldout code-verb distributions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from salt_repro.model import RVQTokenizer
from salt_repro.data import Episodes,sha256


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--data',required=True); p.add_argument('--out',required=True); p.add_argument('--min-count',type=int,default=100); a=p.parse_args()
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    for name,digest in ckpt['config']['data_fingerprints'].items():
        if sha256(Path(a.data)/name)!=digest: raise ValueError('Checkpoint dataset differs')
    m=RVQTokenizer(**ckpt['config']['model']).eval(); m.load_state_dict(ckpt['tokenizer']); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    reports={}; histograms={}
    for split in ['train','val']:
        ds=Episodes(a.data,split); groups=m.config['groups']; codes=m.config['codes']; usage=np.zeros((groups,codes),int); verb_counts={}; num=den=0.
        with torch.no_grad():
            for i,row in enumerate(ds.rows):
                x,mask,_,_=ds.batch([i],'cpu'); rec,_,ids,_=m(x)
                num+=((rec-x).abs()*mask[...,None]).sum().item(); den+=mask.sum().item()*7
                ids=ids.numpy(); counter=verb_counts.setdefault(row['verb'],np.zeros_like(usage))
                for g in range(groups):
                    count=np.bincount(ids[:,g],minlength=codes); usage[g]+=count; counter[g]+=count
        probabilities=usage/np.maximum(usage.sum(1,keepdims=True),1)
        entropy=-(probabilities*np.log(np.maximum(probabilities,1e-30))).sum(1)
        reports[split]=dict(episodes=len(ds),reconstruction_l1=num/den,active_codes_per_group=(usage>0).sum(1).tolist(),perplexity_per_group=np.exp(entropy).tolist(),chunks=int(usage[0].sum()))
        histograms[split]={v:c[0].tolist() for v,c in verb_counts.items()}
    # Figure 4-style selection exclusively on training counts; test reports same selected codes.
    train=histograms['train']; verbs=sorted(train); matrix=np.array([train[v] for v in verbs]).T; counts=matrix.sum(1); probs=matrix/np.maximum(counts[:,None],1)
    selected=[int(i) for i in np.argsort(-probs.max(1)) if counts[i]>=a.min_count][:30]
    reports['first_group_selectivity']=dict(verbs=verbs,selected_code_ids=selected,training_counts=counts[selected].tolist(),train_probabilities=probs[selected].tolist(),minimum_count=a.min_count)
    reports['checkpoint_sha256']=sha256(a.checkpoint); reports['warning']='Per-code selection on training data is descriptive, not causal evidence or a verb-probe F1'
    (root/'metrics.json').write_text(json.dumps(reports,indent=2)); (root/'code_verb_counts.json').write_text(json.dumps(histograms,indent=2)); print(json.dumps(reports,indent=2))


if __name__=='__main__': main()
