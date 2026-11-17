import unittest
import torch
from lr5_schedule import lr_multiplier

class ScheduleTests(unittest.TestCase):
    config=dict(schedule='cosine',warmup_steps=300,target_steps=15000,learning_rate=1e-4,min_learning_rate=2e-6)
    def test_boundaries_and_decay(self):
        c=self.config
        self.assertGreater(lr_multiplier(0,c),0)
        self.assertEqual(lr_multiplier(299,c),1)
        self.assertEqual(lr_multiplier(300,c),1)
        self.assertAlmostEqual(lr_multiplier(14999,c)*c['learning_rate'],2e-6)
        values=[lr_multiplier(s,c) for s in range(300,15000)]
        self.assertTrue(all(a>=b for a,b in zip(values,values[1:])))
    def test_restore_preserves_next_update_lr(self):
        c=self.config
        def make():
            p=torch.nn.Parameter(torch.ones(1))
            o=torch.optim.AdamW([p],lr=c['learning_rate'])
            s=torch.optim.lr_scheduler.LambdaLR(o,lambda step:lr_multiplier(step,c))
            return p,o,s
        p,o,s=make()
        for _ in range(350):
            p.grad=torch.ones_like(p);o.step();s.step();o.zero_grad()
        _,other,restored=make()
        other.load_state_dict(o.state_dict());restored.load_state_dict(s.state_dict())
        self.assertEqual(other.param_groups[0]['lr'],o.param_groups[0]['lr'])
        o.step();s.step();other.step();restored.step()
        self.assertEqual(other.param_groups[0]['lr'],o.param_groups[0]['lr'])

if __name__=='__main__': unittest.main()
