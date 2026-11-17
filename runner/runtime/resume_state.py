"""Atomic complete training snapshots: PyTorch state + TF iterator in one commit."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import uuid


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fingerprint(value):
    if isinstance(value, dict) and value.get('portable_schema') == 1:
        runtime_keys = {'data_root','statistics','base_vlm','vq_dir','vq_weights','selection'}
        value = {k:v for k,v in value.items() if k not in runtime_keys}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another process owns this run: ' + str(path))
        yield


def capture_rng():
    import torch
    import numpy as np
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    import torch
    import numpy as np
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


class Snapshots:
    def __init__(self, run_dir, config, model, optimizer, scheduler, iterator, vq=None, keep=2):
        import tensorflow as tf
        self.run_dir = Path(run_dir)
        self.root = self.run_dir / 'checkpoints'
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.vq, self.keep = vq, keep
        self.tf_checkpoint = tf.train.Checkpoint(iterator=iterator, rng=tf.random.get_global_generator())

    def save(self, step, samples_seen, extra=None):
        import torch
        name = 'step-{:08d}-{}'.format(step, uuid.uuid4().hex[:8])
        tmp, final = self.root / (name + '.tmp'), self.root / name
        tmp.mkdir()
        try:
            # No training or next(iterator) is allowed while this snapshot is written.
            state = {'schema': 1, 'config': self.config, 'fingerprint': fingerprint(self.config),
                     'global_step': step, 'samples_seen': samples_seen,
                     'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                     'scheduler': self.scheduler.state_dict(), 'rng': capture_rng(),
                     'amp': {'dtype': 'bf16' if self.vq is not None else 'fp32', 'grad_scaler': None},
                     'vq': self.vq.state_dict() if self.vq is not None else None,
                     'extra': extra or {}}
            self.tf_checkpoint.write(str(tmp / 'input'))
            torch.save(state, tmp / 'training.pt')
            files = {p.name: p.stat().st_size for p in tmp.iterdir() if p.is_file()}
            for filename in files:
                with (tmp / filename).open('rb') as f:
                    os.fsync(f.fileno())
            atomic_json(tmp / 'manifest.json', {'schema': 1, 'step': step, 'files': files,
                                              'fingerprint': fingerprint(self.config)})
            sync_directory(tmp)
            os.replace(tmp, final)
            sync_directory(self.root)
            latest_path = self.run_dir / 'latest.json'
            old = json.loads(latest_path.read_text()).get('history', []) if latest_path.exists() else []
            history = [name] + old
            atomic_json(latest_path, {'current': name, 'history': history[:self.keep], 'global_step': step,
                                     'samples_seen': samples_seen, 'fingerprint': fingerprint(self.config)})
            # Delete only committed snapshots created by this manager, after the new pointer is durable.
            for stale in history[self.keep:]:
                if re.fullmatch(r'step-\d{8}-[0-9a-f]{8}', stale):
                    candidate = self.root / stale
                    if candidate.is_dir():
                        shutil.rmtree(candidate)
            return final
        except BaseException:
            if tmp.exists():
                shutil.rmtree(tmp)
            raise

    def restore(self):
        import torch
        pointer = self.run_dir / 'latest.json'
        if not pointer.exists():
            return 0, 0, None
        latest = json.loads(pointer.read_text())
        name = latest['current']
        if not re.fullmatch(r'step-\d{8}-[0-9a-f]{8}', name):
            raise RuntimeError('Invalid checkpoint name')
        folder = self.root / name
        manifest = json.loads((folder / 'manifest.json').read_text())
        if manifest['fingerprint'] != fingerprint(self.config):
            raise RuntimeError('Training configuration differs from checkpoint; refusing incompatible resume')
        for filename, size in manifest['files'].items():
            if Path(filename).name != filename or (folder / filename).stat().st_size != size:
                raise RuntimeError('Incomplete checkpoint file: ' + filename)
        state = torch.load(folder / 'training.pt', map_location='cpu', weights_only=False)
        if state['fingerprint'] != fingerprint(self.config) or state['schema'] != 1:
            raise RuntimeError('Incompatible checkpoint payload')
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        if self.vq is not None:
            self.vq.load_state_dict(state['vq'])
            for module in (self.vq.encoder, self.vq.decoder, self.vq.vq_layer):
                module.eval().requires_grad_(False)
        self.tf_checkpoint.read(str(folder / 'input')).assert_consumed()
        # Restore RNG LAST: model/optimizer/iterator construction must not change the continued sequence.
        restore_rng(state['rng'])
        return state['global_step'], state['samples_seen'], name
