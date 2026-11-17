"""Verify the real Bridge iterator resumes at the sample used by segment two."""
import json
from pathlib import Path
import sys

from bridge_stream import setup_runtime, training_dataset

run = Path(sys.argv[1]).resolve()
config = json.loads((run/'run.json').read_text())['training']
setup_runtime(config['seed'], 2)
import tensorflow as tf
stats = json.loads(Path(config['statistics']).read_text())
iterator = iter(training_dataset(config, stats))
latest = json.loads((run/'latest.json').read_text())
first = [name for name in latest['history'] if name.startswith('step-00000001-')]
assert len(first) == 1, first
checkpoint = tf.train.Checkpoint(iterator=iterator, rng=tf.random.get_global_generator())
checkpoint.read(str(run/'checkpoints'/first[0]/'input')).assert_consumed()
next_id = next(iterator)['sample_id'].numpy().decode()
metrics = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
step2 = [row for row in metrics if row['step']==2]
assert len(step2)==1 and step2[0]['first_sample']==next_id, (step2, next_id)
result = {'status':'PASS', 'real_bridge_iterator_next_sample_equal':True,
          'next_sample':next_id, 'checkpoint':first[0], 'run_dir':str(run)}
out = Path(__file__).resolve().parents[1]/'outputs/bridge-resume-input-result.json'
out.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
