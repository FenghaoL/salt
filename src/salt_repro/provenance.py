"""Record the implementation and runtime that produced each training checkpoint."""
import importlib.metadata
import platform
from pathlib import Path
from salt_repro.data import sha256


def provenance(trainer):
    root=Path(__file__).resolve().parents[2]
    paths=['src/salt_repro/model.py','src/salt_repro/data.py',trainer]
    if 'policy' in trainer: paths+=['src/salt_repro/minivla.py','src/salt_repro/policy_interface.py']
    return dict(source_sha256={p:sha256(root/p) for p in paths},python=platform.python_version(),packages={name:importlib.metadata.version(name) for name in ['torch','transformers','numpy']},source_lock_sha256=sha256(root/'sources/lock.json'))
