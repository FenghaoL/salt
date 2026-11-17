"""CPU-only full membership check and exact input-iterator restore test."""
import json,tempfile
from pathlib import Path
from bridge27575_stream import setup_runtime,episode_dataset,training_dataset
from resume_state import atomic_json,file_sha
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets')
SEL=ROOT/'configs/subsets/bridge27575/selection.json'
def main():
 setup_runtime(7,4)
 import tensorflow as tf
 import numpy as np
 selection=json.loads(SEL.read_text());expected=selection['identities']
 data,builder=episode_dataset(DATA,selection_path=SEL)
 # Avoid copying JPEG payloads into Python while auditing every selected trajectory.
 data=data.traj_map(lambda e:{'index':e['_traj_index'][0],'length':tf.shape(e['action'])[0],
  'metadata':tf.nest.map_structure(lambda x:x[0],e['traj_metadata']),
  'instructions':e['language_instruction'],'action':e['action']},num_parallel_calls=1)
 seen=set();frames=0
 for ep in data.as_numpy_iterator():
  i=int(ep['index']);r=expected[str(i)];assert i not in seen
  md=ep['metadata']['episode_metadata']
  assert md['file_path'].decode()==r['metadata_path'],(i,md['file_path'],r['metadata_path'])
  assert int(md['episode_id'])==r['metadata_episode_id'],(i,md,r)
  assert int(ep['length'])==r['standardized_length'],(i,ep['length'],r)
  texts={x.decode() for x in ep['instructions'] if x.strip()}
  assert texts and texts<=set(r['instruction_variants']),(i,texts,r)
  assert np.isfinite(ep['action']).all()
  seen.add(i);frames+=int(ep['length'])
  if len(seen)%2000==0:print('VERIFIED',len(seen),'/',len(expected),flush=True)
 assert len(seen)==27575 and frames==selection['expected_standardized_frames'],(len(seen),frames)
 stats=json.loads((DATA/'bridge_train_statistics.json').read_text())
 cfg={'data_root':str(DATA),'selection':str(SEL),'shuffle_buffer':32,'seed':7,'cpus':4}
 iterator=iter(training_dataset(cfg,stats));first=next(iterator);assert first['action'].shape==(8,7)
 with tempfile.TemporaryDirectory() as temp:
  tf.train.Checkpoint(iterator=iterator,rng=tf.random.get_global_generator()).write(temp+'/input')
  target=[next(iterator)['sample_id'].numpy() for _ in range(5)]
  restored=iter(training_dataset(cfg,stats));tf.train.Checkpoint(iterator=restored,rng=tf.random.get_global_generator()).read(temp+'/input').assert_consumed()
  assert target==[next(restored)['sample_id'].numpy() for _ in range(5)]
 result={'status':'PASS','num_trajectories':len(seen),'standardized_frames':frames,'selection_sha256':file_sha(SEL),
  'membership':'all selected metadata path + episode_id + length + instruction checked against uploaded manifest',
  'input_restore':'next 5 sample IDs identical','normalization':'reuse frozen original full Bridge train statistics','validation':'original Bridge val remains separate; uploaded ZIP has no validation manifest'}
 atomic_json(ROOT/'outputs/bridge27575-validation.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
