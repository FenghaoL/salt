import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from resume_state import atomic_json
from train_27575_cosine_experiment import next_action
from tail_lr_common import multiplier

class ContinuousPlanTests(unittest.TestCase):
 def test_no_intermediate_stops(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);run=root/'branch_C';run.mkdir()
   atomic_json(root/'experiment.json',dict(training=dict(target_steps=15000,fork_step=10000)))
   for step in [0,10000,12000,13000,13500,14999]:
    atomic_json(run/'latest.json',dict(global_step=step))
    self.assertEqual(next_action(root),dict(kind='train',branch='C',stop=15000))
   atomic_json(run/'latest.json',dict(global_step=15000))
   with patch('train_27575_cosine_experiment.archive',return_value=root/'snapshot'):
    self.assertEqual(next_action(root)['kind'],'validate')
 def test_schedule_switch_without_restart(self):
  c=dict(fork_step=10000,target_steps=15000)
  self.assertEqual(multiplier(9999,'C',c),1)
  self.assertEqual(multiplier(10000,'C',c),1)
  self.assertEqual(multiplier(14999,'C',c),.5)

if __name__=='__main__':unittest.main()
