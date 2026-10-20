"""Verify actual frozen-Qwen language loss alone reaches encoder and codebooks."""
import json
from pathlib import Path
import torch
from salt_repro.model import RVQTokenizer,FrozenLMAlignment,sinusoidal
from salt_repro.data import Episodes


torch.set_num_threads(4); torch.manual_seed(42)
ds=Episodes('data/bridge_smoke','train'); actions,_,counts,texts=ds.batch([0,1],'cuda')
tok=RVQTokenizer().cuda(); lm=FrozenLMAlignment('models/Qwen2.5-0.5B').cuda()
_,q,_,_=tok(actions)
loss=lm([(tok.gain*s+sinusoidal(len(s),s.shape[-1],s.device),text) for s,text in zip(q.split(counts),texts)])
loss.backward()
report=dict(alignment_cross_entropy=loss.item(),encoder_gradient_norm=tok.encoder.net[0].weight.grad.norm().item(),codebooks_gradient_norm=tok.codebooks.grad.norm().item(),gain_gradient=tok.gain.grad.item(),lm_parameters_with_grad=sum(p.grad is not None for p in lm.parameters()),lm_trainable_parameters=sum(p.numel() for p in lm.parameters() if p.requires_grad),target_episodes=2)
assert report['encoder_gradient_norm']>0 and report['codebooks_gradient_norm']>0 and report['lm_parameters_with_grad']==0 and report['lm_trainable_parameters']==0
Path('artifacts/alignment_gradient_check.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
