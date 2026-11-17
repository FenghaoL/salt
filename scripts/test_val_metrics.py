"""Ensure validation aligns causal labels around inserted vision tokens."""
from types import SimpleNamespace
import unittest
import torch
from validate_bridge_val import score_batch


class MetricsTests(unittest.TestCase):
    def policy(self,wrong=False):
        def model(**kwargs):
            # Text labels: [ignore, ignore, code10, code11, stop2].
            # Two inserted vision tokens shift the three predictions to 3,4,5.
            logits=torch.zeros(1,7,16)
            logits[0,3,10]=10
            logits[0,4,3 if wrong else 11]=10
            logits[0,5,2]=10
            return SimpleNamespace(logits=logits,loss=torch.tensor(1.25))
        return SimpleNamespace(device=torch.device('cpu'),dtype=None,model=model,groups=2,
                               action_tokenizer=SimpleNamespace(tokenizer_len=12,n_bins=2))
    def batch(self):
        return {'input_ids':torch.zeros(1,5,dtype=torch.long),
                'labels':torch.tensor([[-100,-100,10,11,2]]),
                'pixel_values':torch.zeros(1,3,2,2)}
    def test_visual_prefix_and_causal_shift(self):
        scores=score_batch(self.policy(),self.batch())
        self.assertEqual(scores,{'supervised_tokens':3,'nll_sum':3.75,
                                  'action_tokens':2,'correct_action_tokens':2,'exact_code_chunks':1})
    def test_stop_token_is_excluded_from_action_accuracy(self):
        scores=score_batch(self.policy(wrong=True),self.batch())
        self.assertEqual(scores['correct_action_tokens'],1)
        self.assertEqual(scores['action_tokens'],2)
        self.assertEqual(scores['exact_code_chunks'],0)


if __name__=='__main__':
    unittest.main()
