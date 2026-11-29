"""Validate a native Bridge tokenizer zip and write runner-compatible statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(archive, output):
    required = {'config.json', 'checkpoints/model.pt', 'dataset_statistics.json'}
    with ZipFile(archive) as source:
        manifests = [item for item in source.namelist() if item.endswith('/SHA256SUMS') or item == 'SHA256SUMS']
        if len(manifests) != 1:
            raise ValueError('Expected exactly one SHA256SUMS in the bundle')
        prefix = manifests[0][:-len('SHA256SUMS')]
        hashes = {}
        for line in source.read(manifests[0]).decode().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.lstrip('*')
            if name in hashes or not re.fullmatch('[0-9a-f]{64}', sha):
                raise ValueError('Invalid bundle checksum manifest')
            hashes[name] = sha
        if not required <= hashes.keys():
            raise ValueError('Bundle has no complete tokenizer')
        files = {}
        for name in required:
            entry = source.getinfo(prefix + name)
            if entry.file_size > (128 << 20):
                raise ValueError(f'Unexpectedly large bundle member: {name}')
            files[name] = source.read(entry)
            if digest(files[name]) != hashes[name]:
                raise ValueError(f'Checksum mismatch: {name}')
    config = json.loads(files['config.json'])
    if (config['input_dim_h'], config['input_dim_w'], config['vqvae_groups'],
            config['vqvae_n_embed']) != (8, 7, 7, 256) or config.get('backend') is not None:
        raise ValueError('Expected the native 8x7 Bridge VQ-BeT interface')
    action = json.loads(files['dataset_statistics.json'])['bridge_dataset']['action']
    if action['mask'] != [True] * 6 + [False]:
        raise ValueError('Unexpected Bridge action normalization mask')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'checkpoints').mkdir()
    for name, data in files.items():
        (output / name).write_bytes(data)
    stats = {'scope': 'tokenizer_bundle', 'action': action,
             'bundle_statistics_sha256': hashes['dataset_statistics.json'],
             'tokenizer_weights_sha256': hashes['checkpoints/model.pt']}
    stats_path = output / 'bundle-action-statistics.json'
    stats_path.write_text(json.dumps(stats, indent=2) + '\n')
    print(f'vq_dir: {output.resolve()}')
    print(f'statistics: {stats_path.resolve()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
