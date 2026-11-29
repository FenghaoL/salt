"""Pack action-only episodes from the existing SALT Bridge TFDS reader."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    with open(path, 'rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
        return h.hexdigest()


def prepare(workflow, output, limit):
    from blackwell import disable_legacy_flash_attention
    from bridge27575_stream import episode_dataset, setup_runtime

    disable_legacy_flash_attention()

    work = json.loads(workflow.read_text())
    paths = work['machine']['paths']
    setup_runtime(work['experiment']['training']['seed'], work['machine']['slurm']['train_cpus'])
    if sha(paths['selection']) != work['experiment']['training']['selection_sha256']:
        raise ValueError('The 27575 selection manifest changed')
    stats = json.loads(Path(paths['statistics']).read_text())['action']
    low, high = (np.asarray(stats[key], dtype=np.float32) for key in ('q01', 'q99'))
    data, _ = episode_dataset(paths['data_root'], selection_path=paths['selection'])
    actions, texts, ids, offsets = [], [], [], [0]
    # Project away camera observations before converting TF elements to NumPy.
    data = data.map(lambda episode: (episode['action'], episode['language_instruction'],
                                     episode['_traj_index'][0]), num_parallel_calls=1, deterministic=True)
    for raw, labels, episode_id in data.as_numpy_iterator():
        nonempty = [label.decode('utf-8').strip() for label in labels if label.strip()]
        if not len(raw) or not nonempty:
            continue
        if len(set(nonempty)) != 1:
            raise ValueError(f'Episode {episode_id} has conflicting instructions')
        normalized = raw.astype(np.float32, copy=True)
        normalized[:, :6] = np.clip(2 * (normalized[:, :6] - low[:6]) /
                                     (high[:6] - low[:6] + 1e-8) - 1, -1, 1)
        if not np.isfinite(normalized).all():
            raise ValueError(f'Non-finite action in episode {episode_id}')
        actions.append(normalized)
        texts.append(nonempty[0])
        ids.append(int(episode_id))
        offsets.append(offsets[-1] + len(normalized))
        if limit and len(ids) >= limit:
            break
    if not actions or len(set(ids)) != len(ids) or (limit and len(ids) != limit):
        raise ValueError('Incomplete or duplicate episodes')
    metadata = dict(selection_sha256=sha(paths['selection']), statistics_sha256=sha(paths['statistics']),
                    selection_count=work['experiment']['training']['selection_episodes'],
                    packed_count=len(ids), smoke_limit=limit)
    temporary = output.with_suffix('.partial')
    with temporary.open('xb') as f:
        np.savez(f, actions=np.concatenate(actions), texts=np.asarray(texts), ids=np.asarray(ids),
                 offsets=np.asarray(offsets), metadata=json.dumps(metadata, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, output)
    print(json.dumps(metadata), flush=True)


class Episodes:
    def __init__(self, packed, horizon=8):
        with np.load(packed, allow_pickle=False) as data:
            self.actions, self.offsets = data['actions'], data['offsets']
            self.texts, self.ids = data['texts'], data['ids']
            self.metadata = json.loads(data['metadata'].item())
        self.horizon = horizon

    def __len__(self):
        return len(self.ids)

    def batch(self, indices, device):
        chunks, masks, counts, texts = [], [], [], []
        for index in indices:
            action = self.actions[self.offsets[index]:self.offsets[index + 1]]
            blocks = (len(action) + self.horizon - 1) // self.horizon
            length = blocks * self.horizon
            padded = np.concatenate((action, np.repeat(action[-1:], length - len(action), axis=0)))
            chunks.append(padded.reshape(blocks, self.horizon, 7))
            masks.append((np.arange(length) < len(action)).reshape(blocks, self.horizon))
            counts.append(blocks)
            texts.append(str(self.texts[index]))
        return (torch_tensor(np.concatenate(chunks), device), torch_tensor(np.concatenate(masks), device),
                counts, texts)


def torch_tensor(a, device):
    import torch
    return torch.from_numpy(a).to(device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.limit < 0:
        parser.error('Expected a new output and non-negative episode limit')
    prepare(args.workflow, args.output, args.limit)
