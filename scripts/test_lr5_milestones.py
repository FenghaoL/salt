import json
import tempfile
import unittest
from pathlib import Path
from train_bridge6400_lr5_chain import archive_milestone, next_milestone
from resume_state import atomic_json

class MilestoneTests(unittest.TestCase):
    def test_final_milestone_stops(self):
        self.assertEqual(next_milestone(6000,[6000,10000]),10000)
        self.assertIsNone(next_milestone(10000,[6000,10000]))
    def test_archive_survives_rolling_checkpoint_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);name='step-00006000-1234abcd'
            folder=root/'checkpoints'/name;folder.mkdir(parents=True)
            (folder/'training.pt').write_bytes(b'full-state')
            atomic_json(root/'latest.json',dict(current=name,global_step=6000))
            atomic_json(root/'run.json',dict(training=dict(seed=7)))
            atomic_json(root/'status.json',dict(global_step=6000))
            archive=archive_milestone(root,6000)
            self.assertEqual((archive/'checkpoints'/name/'training.pt').stat().st_ino,(folder/'training.pt').stat().st_ino)
            self.assertEqual(archive_milestone(root,6000),archive)
            (folder/'training.pt').unlink()
            self.assertEqual((archive/'checkpoints'/name/'training.pt').read_bytes(),b'full-state')
    def test_archive_rejects_wrong_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);atomic_json(root/'latest.json',dict(global_step=5900))
            with self.assertRaisesRegex(RuntimeError,'not committed'):archive_milestone(root,6000)

if __name__=='__main__':unittest.main()
