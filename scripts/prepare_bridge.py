"""TFRecord -> audited episodes. Never split chunks across train/validation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile
import numpy as np
import spacy
from salt_repro.data import bridge_transform, sha256
from salt_repro.tfrecord import records


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',default='data/raw'); p.add_argument('--out',default='data/bridge')
    p.add_argument('--min-verb-count',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.jsonl').exists(): raise FileExistsError('Use a new output directory; preserve existing splits')
    nlp=spacy.load('en_core_web_sm')
    candidates=[]; sources=[]; rejected=Counter()
    # Materialize each episode immediately; do not retain full RGB dataset in RAM.
    (root/'episodes').mkdir(exist_ok=True); (root/'images').mkdir(exist_ok=True)
    for path in sorted(Path(a.raw).glob('*.tfrecord-*')):
        sources.append(dict(file=path.name,sha256=sha256(path),bytes=path.stat().st_size))
        for index,ex in enumerate(records(path)):
            instruction=next((v.decode('utf8').strip() for v in ex.get('steps/language_instruction',[]) if v.strip()),'')
            if not instruction: rejected['empty_instruction']+=1; continue
            doc=nlp(instruction)
            verb=next((t.lemma_.lower() for t in doc if t.dep_=='ROOT' and t.pos_=='VERB'),None)
            if verb is None: verb=next((t.lemma_.lower() for t in doc if t.pos_=='VERB'),None)
            if verb is None: rejected['no_spacy_verb']+=1; continue
            actions=np.asarray(ex['steps/action'],dtype=np.float32).reshape(-1,7)
            states=np.asarray(ex['steps/observation/state'],dtype=np.float32).reshape(-1,7)
            if len(actions)<4 or not np.isfinite(actions).all() or not np.isfinite(states).all(): rejected['invalid_action']+=1; continue
            # Source coordinates retained to locate aligned images for VLA training later.
            actions=bridge_transform(actions,states)
            key=f'{path.name}:{index:06d}'
            i=len(candidates); relative=f'episodes/{i:06d}.npz'
            np.savez_compressed(root/relative,actions=actions)
            image_archive=root/'images'/f'{i:06d}.zip'
            images=ex.get('steps/observation/image_0',[])[1:-1]
            if len(images)!=len(actions): raise ValueError('Image/action alignment mismatch')
            with zipfile.ZipFile(image_archive,'w',compression=zipfile.ZIP_STORED) as archive:
                for j,image in enumerate(images): archive.writestr(f'{j:04d}.jpg',image)
            candidates.append(dict(episode_id=key,source_file=path.name,source_record=index,instruction=instruction,verb=verb,length=len(actions),path=relative,image_archive=str(image_archive.relative_to(root))))
    # Split before filtering. Counts are evaluated on TRAIN ONLY.
    rng=np.random.default_rng(a.seed); order=rng.permutation(len(candidates)); nval=max(1,int(round(len(order)*.1)))
    val=set(order[:nval].tolist())
    counts=Counter(r['verb'] for i,r in enumerate(candidates) if i not in val)
    keep={v for v,n in counts.items() if n>=a.min_verb_count}
    rows=[]; train_actions=[]
    (root/'episodes').mkdir(exist_ok=True)
    (root/'images').mkdir(exist_ok=True)
    for i,row in enumerate(candidates):
        if row['verb'] not in keep: rejected['low_frequency_verb']+=1; continue
        row['split']='val' if i in val else 'train'; rows.append(row)
        if row['split']=='train': train_actions.append(np.load(root/row['path'])['actions'])
    if not train_actions or not any(r['split']=='val' for r in rows): raise ValueError('Too few episodes; download more shards or lower --min-verb-count for SMOKE ONLY')
    all_train=np.concatenate(train_actions)
    stats=dict(q01=np.quantile(all_train,.01,axis=0).tolist(),q99=np.quantile(all_train,.99,axis=0).tolist(),mask=[True]*6+[False],fitted_on='train_only',transform='bridge_orig_remove_first_reached_state_delta_drop_last',seed=a.seed)
    (root/'normalization.json').write_text(json.dumps(stats,indent=2))
    (root/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    report=dict(seed=a.seed,sources=sources,manifest_sha256=sha256(root/'manifest.jsonl'),normalization_sha256=sha256(root/'normalization.json'),episodes=len(rows),splits=dict(Counter(r['split'] for r in rows)),verbs=dict(Counter(r['verb'] for r in rows)),rejected=dict(rejected),min_verb_train_count=a.min_verb_count,warning='Independent filtering/split; NOT author episode IDs; partial downloads are smoke data only')
    (root/'dataset_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
