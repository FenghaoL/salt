"""Fetch the Bridge RVQ checkpoint linked by official MiniVLA; record provenance."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Stanford-ILIAD/pretrain_vq'
REVISION = '30ef2227f97dde1abb6d522ea80af85384235008'
PREFIX = 'pretrain_modvq+mx-bridge_dataset+fach-7+ng-7+nemb-256+nlatent-512'
DEST = ROOT / 'checkpoints/tokenizer/bridge_vqvae'


def main():
    revision = REVISION
    records = []
    for name in ['config.json', 'checkpoints/model.pt']:
        source = Path(hf_hub_download(REPO, PREFIX + '/' + name, revision=revision))
        target = DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise RuntimeError('Refusing to overwrite different existing artifact: ' + str(target))
        if not target.exists():
            shutil.copy2(source, target)
        records.append({'file': name, 'bytes': target.stat().st_size,
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    config = json.loads((DEST / 'config.json').read_text())
    expected = dict(input_dim_w=7, input_dim_h=8, n_latent_dims=512, vqvae_n_embed=256, vqvae_groups=7)
    if any(config[k] != v for k, v in expected.items()):
        raise RuntimeError('Unexpected published Bridge VQ config: ' + repr(config))
    provenance = {'repo_id': REPO, 'revision': revision, 'subdirectory': PREFIX,
                  'implementation_repo': 'https://github.com/jayLEE0301/vq_bet_official',
                  'implementation_commit': subprocess.check_output(
                      ['git', '-C', str(ROOT / 'external/vq_bet_official'), 'rev-parse', 'HEAD'], text=True).strip(),
                  'files': records,
                  'scope': 'Official MiniVLA Bridge reconstruction-only RVQ baseline; NOT a SALT-aligned tokenizer.',
                  'paper_provenance_limit': 'SALT paper mentions Stanford Bridge tokenizer but does not specify this exact HF revision.'}
    (DEST / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
