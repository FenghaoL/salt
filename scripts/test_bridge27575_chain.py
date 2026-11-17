"""Control-plane tests use mocked Slurm; no real jobs are submitted."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import train_bridge27575_chain
from resume_state import atomic_json


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        atomic_json(self.root/'run.json', {'training':{'mode':'minivla','cpus':4},
                    'slurm':{'account':'cse595f26_class','walltime':'04:00:00','stop_before':600,
                             'partition':'spgpu','memory':'48G'}})
    def tearDown(self):
        self.tmp.cleanup()

    def test_dependency_and_idempotent_submission(self):
        with patch('train_bridge27575_chain.subprocess.run',return_value=subprocess.CompletedProcess([],0,'12345\n','')) as run:
            self.assertEqual(train_bridge27575_chain.submit(self.root,parent='777',segment=1),'12345')
            self.assertEqual(train_bridge27575_chain.submit(self.root,parent='777',segment=1),'12345')
            self.assertEqual(run.call_count,1)
            cmd=run.call_args.args[0]
            self.assertIn('--dependency=afterok:777',cmd)
            self.assertIn('--signal=B:USR1@600',cmd)
            self.assertIn('--account=cse595f26_class',cmd)
            self.assertIn('--time=04:00:00',cmd)
            self.assertIn('--gres=gpu:rtx_pro_6000_blackwell:1',cmd)

    def test_active_job_does_not_clear_pause_or_duplicate(self):
        atomic_json(self.root/'chain.json',{'state':'paused','job_id':'777'})
        self.root.joinpath('PAUSE').write_text('pause')
        with patch('train_bridge27575_chain.subprocess.run',return_value=subprocess.CompletedProcess([],0,'RUNNING\n','')) as run:
            with self.assertRaisesRegex(RuntimeError,'active/queued'):
                train_bridge27575_chain.submit(self.root,clear_pause=True)
            self.assertTrue(self.root.joinpath('PAUSE').exists())
            self.assertEqual(run.call_count,1)

    def test_old_job_can_resume_after_scheduler_forgot_id(self):
        atomic_json(self.root/'chain.json',{'state':'paused','job_id':'777'})
        responses=[subprocess.CompletedProcess([],1,'','slurm_load_jobs error: Invalid job id specified'),
                   subprocess.CompletedProcess([],0,'888\n','')]
        with patch('train_bridge27575_chain.subprocess.run',side_effect=responses):
            self.assertEqual(train_bridge27575_chain.submit(self.root),'888')

    def test_uncertain_submit_is_not_retried(self):
        with patch('train_bridge27575_chain.subprocess.run',side_effect=subprocess.TimeoutExpired('sbatch',60)):
            with self.assertRaises(subprocess.TimeoutExpired):
                train_bridge27575_chain.submit(self.root)
        with patch('train_bridge27575_chain.subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError,'uncertain'):
                train_bridge27575_chain.submit(self.root)
            run.assert_not_called()


if __name__=='__main__':
    unittest.main()
