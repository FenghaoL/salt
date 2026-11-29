"""Validate a shipped native tokenizer's action-normalization contract."""
import json
import math
from pathlib import Path

from resume_state import file_sha


def validate_statistics(path, vq_dir):
    stats = json.loads(Path(path).read_text())
    action = stats['action']
    low, high = action['q01'], action['q99']
    if (len(low) != 7 or len(high) != 7 or not all(
            math.isfinite(a) and math.isfinite(b) and a < b for a, b in zip(low, high))):
        raise ValueError('Expected finite Bridge q01/q99 bounds in seven action dimensions')
    if stats['scope'] == 'full_train':
        return
    if stats['scope'] != 'tokenizer_bundle':
        raise ValueError('Unsupported normalization statistics scope')
    source = Path(vq_dir) / 'dataset_statistics.json'
    if file_sha(source) != stats['bundle_statistics_sha256']:
        raise ValueError('Tokenizer bundle statistics hash mismatch')
    expected = json.loads(source.read_text())['bridge_dataset']['action']
    if action != expected or expected['mask'] != [True] * 6 + [False] or (low[6], high[6]) != (0, 1):
        raise ValueError('Bridge normalization payload or gripper convention mismatch')
