import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from resume_state import atomic_json,fingerprint
from tail_lr_common import multiplier,fork_run,audit_samples,archive
from tail_lr_experiment import next_action

class ExperimentTests(unittest.TestCase):
    def test_schedule_boundaries(self):
        c=dict(fork_step=10000,target_steps=15000)
        for b in ['prefix','A','B','C','D']:self.assertEqual(multiplier(9999,b,c),1)
        self.assertEqual(multiplier(10000,'B',c),.5)
        for b in ['C','D']:
            self.assertEqual(multiplier(10000,b,c),1)
            self.assertEqual(multiplier(14999,b,c),.5)
            values=[multiplier(s,b,c) for s in range(10000,15000)]
            self.assertTrue(all(x>=y for x,y in zip(values,values[1:])))
        self.assertAlmostEqual(multiplier(12499.5,'C',c),.75)
        self.assertAlmostEqual(multiplier(12499.5,'D',c),.75)
    def test_fork_keeps_full_state_and_immutable_training_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prefix=root/'prefix';prefix.mkdir();c=dict(training=dict(fork_step=4),branch='prefix')
            atomic_json(prefix/'run.json',c);atomic_json(prefix/'status.json',dict(global_step=4))
            name='step-00000004-1234abcd';d=prefix/'checkpoints'/name;d.mkdir(parents=True);(d/'training.pt').write_bytes(b'optimizer-data-RNG')
            atomic_json(prefix/'latest.json',dict(current=name,global_step=4,fingerprint=fingerprint(c['training']),history=[name,'old']))
            archive(prefix,4)
            for b in ['A','B','C','D']:
                dest=root/f'branch_{b}';fork_run(prefix,dest,b);fork_run(prefix,dest,b)
                full=json.loads((dest/'run.json').read_text());self.assertEqual(full['training'],c['training'])
                self.assertEqual((dest/'checkpoints'/name/'training.pt').stat().st_ino,(d/'training.pt').stat().st_ino)
                self.assertEqual(json.loads((dest/'latest.json').read_text())['history'],[name])
    def test_sample_audit_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for b,digest in [('A','same'),('B','wrong')]:
                d=root/f'branch_{b}';d.mkdir();(d/'metrics.jsonl').write_text(json.dumps(dict(step=10001,sample_digest=digest))+'\n')
            with self.assertRaisesRegex(RuntimeError,'differs'):audit_samples(root,'B')
    def test_planner_serializes_validation_before_next_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);atomic_json(root/'experiment.json',dict(training=dict(fork_step=4),milestones=[6,8,10]))
            for b,step in [('prefix',4),('branch_A',6)]:
                run=root/b;run.mkdir();atomic_json(run/'latest.json',dict(global_step=step))
            with patch('tail_lr_experiment.archive',return_value=root/'snapshot'),patch('tail_lr_experiment.fork_run'):
                action=next_action(root);self.assertEqual(action['kind'],'validate');self.assertEqual(action['stop'],6)
                atomic_json(root/'branch_A/validation-step-00000006.json',{})
                action=next_action(root);self.assertEqual(action,dict(kind='train',branch='A',stop=8))

if __name__=='__main__':unittest.main()
