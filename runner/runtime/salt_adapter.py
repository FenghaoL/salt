"""Expose a frozen local SALT tokenizer through MiniVLA's action interface."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from salt_model import ResidualTokenizer


class FrozenRVQ(ResidualTokenizer):
    vqvae_groups = ResidualTokenizer.groups
    input_dim_h = ResidualTokenizer.horizon
    input_dim_w = ResidualTokenizer.action_dim

    @torch.inference_mode()
    def get_code(self, actions):
        latent = self.encoder(actions.flatten(-2))
        quantized, ids, _ = self.quantize(latent)
        return quantized, ids

    def draw_code_forward(self, ids):
        return self.embed_codes(ids)

    def get_action_from_latent(self, latent):
        return self.decode_latent(latent)


class SALTActionTokenizer:
    def __init__(self, text_tokenizer, directory, expected_sha, statistics_sha):
        self.tokenizer = text_tokenizer
        self.device = 'cpu'
        weights = Path(directory) / 'checkpoints/model.pt'
        h = hashlib.sha256()
        with weights.open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        if h.hexdigest() != expected_sha:
            raise ValueError('SALT action weights differ from the pinned artifact')
        # Keep policy/tokenizer initialization independent of adapter construction.
        with torch.random.fork_rng(devices=[]):
            self.vq_vae = FrozenRVQ()
        state = torch.load(weights, map_location='cpu', weights_only=True)
        if state['backend'] != 'salt-rvq-v1':
            raise ValueError('Unknown local tokenizer checkpoint format')
        if state['settings']['input']['statistics_sha256'] != statistics_sha:
            raise ValueError('Tokenizer and policy normalization statistics differ')
        self.vq_vae.load_state_dict(state['state'], strict=True)
        self.vq_vae.eval().requires_grad_(False)
        self.n_bins = self.vq_vae.codes
        self.tokenizer_len = len(text_tokenizer)
        self.action_token_begin_idx = self.tokenizer_len - self.n_bins - 1
        self.action_token_end_idx = self.tokenizer_len
        for i in range(self.tokenizer_len - self.n_bins, self.tokenizer_len):
            rendered = text_tokenizer.decode([i])
            if text_tokenizer.encode(rendered, add_special_tokens=False) != [i]:
                raise ValueError('Expected MiniVLA reserved Qwen action token IDs')

    @property
    def required_future_horizon(self):
        return self.vq_vae.horizon - 1

    @torch.inference_mode()
    def __call__(self, actions):
        tensor = torch.as_tensor(actions, dtype=torch.float32).reshape(
            1, self.vq_vae.horizon, self.vq_vae.action_dim)
        _, codes = self.vq_vae.get_code(tensor)
        ids = (self.tokenizer_len - 1 - codes[0]).tolist()
        result = self.tokenizer.decode(ids)
        if self.tokenizer.encode(result, add_special_tokens=False) != ids:
            raise RuntimeError('Action token sequence changed during string round trip')
        return result

    @torch.inference_mode()
    def decode_token_ids_to_actions(self, ids):
        ids = np.asarray(ids)
        codes = torch.from_numpy(self.tokenizer_len - 1 - ids).reshape(-1, self.vq_vae.groups)
        actions = self.vq_vae.decode_latent(self.vq_vae.embed_codes(codes))[:, 0]
        return actions[0] if ids.ndim == 1 else actions


def load_action_tokenizer(text_tokenizer, config):
    directory = Path(config['vq_dir'])
    kind = json.loads((directory / 'config.json').read_text()).get('backend')
    if kind == 'salt-rvq-v1':
        return SALTActionTokenizer(text_tokenizer, directory, config['vq_weights_sha256'],
                                   config['statistics_sha256'])
    if kind is not None:
        raise ValueError(f'Unknown tokenizer backend: {kind}')
    from prismatic.vla.action_tokenizer import VQActionTokenizer
    return VQActionTokenizer(text_tokenizer, vq_vae_path=directory, device='cpu', use_extra=True)


def freeze_action_model(vq):
    if isinstance(vq, FrozenRVQ):
        vq.eval().requires_grad_(False)
    else:
        for module in (vq.encoder, vq.decoder, vq.vq_layer):
            module.eval().requires_grad_(False)
