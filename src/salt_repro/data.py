"""Episode boundaries, action transforms and train-only normalization."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bridge_transform(actions, states):
    # Matches bridge_orig_dataset_transform + relabel_bridge_actions upstream.
    actions, states = actions[1:].copy(), states[1:]
    carry = actions[-1, -1]
    for i in reversed(range(len(actions))):
        if actions[i, -1] > .95:
            carry = 1.
        elif actions[i, -1] < .05:
            carry = 0.
        actions[i, -1] = carry
    return np.concatenate([states[1:, :6] - states[:-1, :6], actions[:-1, -1:]], axis=-1).astype(np.float32)


def normalize(a, stats):
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
    b = a.copy()
    b[..., :6] = np.clip(2*(a[..., :6]-lo[:6])/np.maximum(hi[:6]-lo[:6], 1e-6)-1, -1, 1)
    return b.astype(np.float32)


def unnormalize(a, stats):
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
    b = a.copy()
    b[..., :6] = (a[..., :6]+1)/2*(hi[:6]-lo[:6])+lo[:6]
    b[..., -1] = (a[..., -1] > .5).astype(np.float32)
    return b


class Episodes:
    def __init__(self, root, split, horizon=8):
        self.root, self.horizon = Path(root), horizon
        self.manifest_path = self.root / "manifest.jsonl"
        self.rows = [json.loads(x) for x in self.manifest_path.read_text().splitlines() if json.loads(x)["split"] == split]
        self.stats = json.loads((self.root / "normalization.json").read_text())
        self.actions = [normalize(np.load(self.root / r["path"])["actions"], self.stats) for r in self.rows]
        if not self.rows:
            raise ValueError(f"No {split} episodes in {root}")

    def __len__(self):
        return len(self.rows)

    def batch(self, indices, device):
        chunks, masks, counts, texts = [], [], [], []
        h = self.horizon
        for i in indices:
            a = self.actions[i]
            n = (len(a)+h-1)//h
            padded = np.concatenate([a, np.repeat(a[-1:], n*h-len(a), axis=0)])
            chunks.append(padded.reshape(n, h, 7))
            masks.append((np.arange(n*h)<len(a)).reshape(n,h))
            counts.append(n)
            texts.append(self.rows[i]["instruction"])
        return (torch.from_numpy(np.concatenate(chunks)).to(device),
                torch.from_numpy(np.concatenate(masks)).to(device), counts, texts)
