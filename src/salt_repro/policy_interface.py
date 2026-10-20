"""Frozen tokenizer adapter for miniVLA; strict IDs and full action chunks."""
from collections import deque
from pathlib import Path
import numpy as np
import torch
from salt_repro.model import RVQTokenizer
from salt_repro.data import sha256, unnormalize


class SALTActionTokenizer:
    def __init__(self, tokenizer, checkpoint, device='cpu'):
        self.tokenizer=tokenizer; self.device=device
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
        self.vq=RVQTokenizer(**ckpt['config']['model']).to(device).eval()
        self.vq.load_state_dict(ckpt['tokenizer']); self.vq.requires_grad_(False)
        self.n_bins=self.vq.config['codes']; self.tokenizer_len=len(tokenizer)
        self.action_token_begin_idx=self.tokenizer_len-self.n_bins-1
        self.action_token_end_idx=self.tokenizer_len
        self.checkpoint_sha256=sha256(checkpoint); self.normalization=ckpt['normalization']
        # Verify reserved action IDs survive string encode/decode. No silent text-token collision.
        for code in range(self.n_bins):
            token_id=self.tokenizer_len-1-code
            text=tokenizer.decode([token_id])
            if tokenizer.encode(text,add_special_tokens=False)!=[token_id]:
                raise ValueError('miniVLA requires its Qwen extra-token vocabulary')

    @property
    def required_future_horizon(self): return self.vq.config['horizon']-1

    def __call__(self, action):
        a=torch.as_tensor(action,dtype=torch.float32,device=self.device).reshape(1,self.vq.config['horizon'],7)
        with torch.no_grad(): _,_,ids,_=self.vq(a)
        return self.tokenizer.decode((self.tokenizer_len-1-ids[0]).cpu().tolist())

    def decode_token_ids_to_action_chunks(self, ids):
        ids=np.asarray(ids); codes=self.tokenizer_len-1-ids
        if codes.size%self.vq.config['groups']: raise ValueError('Incomplete action code sequence')
        with torch.no_grad():
            return self.vq.decode(torch.as_tensor(codes,device=self.device).reshape(-1,self.vq.config['groups'])).cpu().numpy()

    def decode_token_ids_to_actions(self, ids):
        # Backward-compatible upstream training metric, never use this for chunk execution.
        return self.decode_token_ids_to_action_chunks(ids)[:,0].squeeze(0) if np.asarray(ids).ndim==1 else self.decode_token_ids_to_action_chunks(ids)[:,0]


class ActionChunkQueue:
    def __init__(self): self.queue=deque()
    def reset(self): self.queue.clear()
    def step(self, predict_chunk):
        if not self.queue:
            chunk=np.asarray(predict_chunk())
            if chunk.shape!=(8,7) or not np.isfinite(chunk).all(): raise ValueError('Policy must produce a finite [8,7] action chunk')
            self.queue.extend(chunk)
        return self.queue.popleft()


def simulator_action(raw):
    from transforms3d.euler import euler2axangle
    action=np.asarray(raw,dtype=np.float32).copy()
    axis,angle=euler2axangle(*action[3:6]); action[3:6]=axis*angle
    # Bridge g=1 open -> ManiSkill +1 open; g=0 close -> -1 close.
    action[-1]=1 if action[-1]>.5 else -1
    return action
