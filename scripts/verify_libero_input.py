"""CPU check: action alignment, RVQ code range and exact TF iterator restoration."""
import argparse,json,tempfile
from pathlib import Path
from libero_stream import setup_runtime,training_dataset

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--statistics',type=Path,required=True);a=p.parse_args()
 setup_runtime(7,4)
 import tensorflow as tf
 import numpy as np
 import torch
 from vqvae.vqvae import VqVae
 stats=json.loads(a.statistics.read_text());conf={'data_root':str(a.data_root),'train_split':'train[:95%]','shuffle_buffer':16,'seed':7,'cpus':4}
 data=training_dataset(conf,stats);it=iter(data);record=next(it)
 assert record['action'].shape==(8,7),record['action'].shape
 assert record['observation']['image_primary'].dtype==tf.string
 assert record['task']['language_instruction'].numpy()[0]
 actions=record['action'].numpy();assert np.isfinite(actions).all() and abs(actions).max()<=1.00001
 with tempfile.TemporaryDirectory() as folder:
  cp=tf.train.Checkpoint(iterator=it);cp.write(folder+'/input');expected=[next(it)['sample_id'].numpy() for _ in range(5)]
  restored=iter(training_dataset(conf,stats));tf.train.Checkpoint(iterator=restored).read(folder+'/input').assert_consumed()
  actual=[next(restored)['sample_id'].numpy() for _ in range(5)]
  assert all(np.array_equal(x,y) for x,y in zip(expected,actual))
 vqpath=Path(__file__).resolve().parents[1]/'checkpoints/tokenizer/libero_vqvae'
 cfg=json.loads((vqpath/'config.json').read_text());cfg.update(device='cpu',eval=True,load_dir=str(vqpath/'checkpoints/model.pt'))
 vq=VqVae(**cfg)
 with torch.no_grad():
  _,codes=vq.get_code(torch.tensor(actions)[None])
 assert codes.shape==(1,7),codes.shape
 assert codes.min()>=0 and codes.max()<128
 print('LIBERO_INPUT_PASS',record['sample_id'].numpy().decode(),'codes',codes.tolist(),flush=True)
if __name__=='__main__':main()
