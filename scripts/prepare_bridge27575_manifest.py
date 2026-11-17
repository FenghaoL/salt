"""Validate uploaded selection manifest and map original shard/record IDs to TFDS indices."""
import json,zipfile,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets')
DEST=ROOT/'configs/subsets/bridge27575'
def prepare():
 DEST.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(ROOT/'27575.zip') as z:
  payload=z.read('27575/train.jsonl');subset=json.loads(z.read('27575/subset.json'))
  assert hashlib.sha256(payload).hexdigest()==subset['train_manifest_sha256']
  rows=[json.loads(x) for x in payload.splitlines()];assert len(rows)==27575
  for name in ['train.jsonl','subset.json','materialized.json']:
   target=DEST/name;content=z.read('27575/'+name)
   if target.exists() and target.read_bytes()!=content:raise RuntimeError('Frozen artifact differs: '+str(target))
   target.write_bytes(content)
 info=json.loads((DATA/'bridge_orig/1.0.0/dataset_info.json').read_text())
 lengths=next(x['shardLengths'] for x in info['splits'] if x['name']=='train')
 offsets=[];total=0
 for n in lengths:offsets.append(total);total+=int(n)
 identities={}
 for r in rows:
  m=re.fullmatch(r'bridge_dataset-train.tfrecord-(\d{5})-of-(\d{5})',r['source_file']);assert m
  shard,count=map(int,m.groups());record=r['source_record']
  assert count==len(lengths) and 0<=record<int(lengths[shard])
  assert r['original_split']=='train' and r['has_language'] and r['numeric_valid']
  idx=offsets[shard]+record;assert str(idx) not in identities
  identities[str(idx)]={k:r[k] for k in ['episode_id','raw_length','standardized_length','metadata_episode_id','metadata_path','instruction_variants']}
 selection={'schema':1,'num_selected':len(identities),'original_train_episodes':total,'indices':sorted(map(int,identities)),
 'manifest_sha256':hashlib.sha256(payload).hexdigest(),'dataset_info_sha256':hashlib.sha256((DATA/'bridge_orig/1.0.0/dataset_info.json').read_bytes()).hexdigest(),
 'expected_standardized_frames':sum(r['standardized_length'] for r in rows),'identities':identities}
 (DEST/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
 print('MANIFEST_PASS',len(identities),'trajectories',selection['expected_standardized_frames'],'frames',flush=True)
if __name__=='__main__':prepare()
