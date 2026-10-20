import random
import numpy as np
import torch
import struct
import pytest
from salt_repro.model import RVQTokenizer,SALTObjective,sinusoidal
from salt_repro.data import bridge_transform,normalize,unnormalize
from salt_repro.policy_interface import ActionChunkQueue


def test_alignment_gradient_reaches_encoder_and_codebooks():
    # Isolate the alignment path, with zero recon/VQ contribution.
    torch.manual_seed(3)
    m=RVQTokenizer(latent_dim=16,codes=8)
    _,q,ids,_=m(torch.randn(2,8,7))
    q.square().mean().backward()
    assert m.encoder.net[0].weight.grad.abs().sum()>0
    assert m.codebooks.grad.abs().sum()>0
    assert ids.shape==(2,7)


def test_episode_alignment_masks_padding_and_freezes_lm():
    from torch import nn
    class TestLM(nn.Module):
        dim=16
        def __init__(self):
            super().__init__()
            self.frozen=nn.Linear(16,3).requires_grad_(False)
        def forward(self, pairs):
            assert [len(q) for q,_ in pairs]==[1,2]
            return sum(self.frozen(q).square().mean() for q,_ in pairs)
    m=RVQTokenizer(latent_dim=16,codes=8)
    lm=TestLM(); obj=SALTObjective(m,lm,.1)
    loss,metrics=obj(torch.randn(3,8,7),torch.ones(3,8,dtype=torch.bool),[1,2],['put it','move it'])
    loss.backward()
    assert metrics['align']>0
    assert lm.frozen.weight.grad is None
    assert m.gain.grad is not None
    assert sinusoidal(3,15,'cpu').shape==(3,15)


def test_decode_is_sum_of_ordered_residual_codes():
    m=RVQTokenizer(latent_dim=16,codes=8).eval()
    with torch.no_grad():
        r,_,ids,_=m(torch.randn(3,8,7))
        torch.testing.assert_close(r,m.decode(ids),atol=1e-6,rtol=1e-5)


def test_full_chunk_queue_and_reset():
    q=ActionChunkQueue(); calls=[]
    chunk=np.arange(56).reshape(8,7)
    def predict(): calls.append(1); return chunk
    for j in range(8): np.testing.assert_array_equal(q.step(predict),chunk[j])
    assert len(calls)==1
    q.step(predict); assert len(calls)==2
    q.reset(); np.testing.assert_array_equal(q.step(predict),chunk[0]); assert len(calls)==3


def test_bridge_alignment_and_normalization():
    actions=np.zeros((5,7),np.float32); actions[:,-1]=[1,.4,0,1,1]
    states=np.arange(35,dtype=np.float32).reshape(5,7)
    transformed=bridge_transform(actions,states)
    assert transformed.shape==(3,7)
    np.testing.assert_array_equal(transformed[:,:6],7)
    np.testing.assert_array_equal(transformed[:,-1],[0,0,1])
    stats=dict(q01=[-10]*7,q99=[10]*7)
    np.testing.assert_allclose(unnormalize(normalize(transformed,stats),stats),transformed,atol=1e-5)


def test_tfrecord_crc_and_truncation(tmp_path):
    from salt_repro.tfrecord import Example,records,masked_crc
    ex=Example(); ex.features.feature['steps/action'].float_list.value.extend([1.,2.])
    data=ex.SerializeToString(); header=struct.pack('<Q',len(data))
    record=header+struct.pack('<I',masked_crc(header))+data+struct.pack('<I',masked_crc(data))
    path=tmp_path/'sample.tfrecord'; path.write_bytes(record)
    assert list(records(path))==[{'steps/action':[1.,2.]}]
    path.write_bytes(record[:-1])
    with pytest.raises(ValueError,match='Truncated'): list(records(path))
    path.write_bytes(record[:-1]+bytes([record[-1]^1]))
    with pytest.raises(ValueError,match='CRC'): list(records(path))
