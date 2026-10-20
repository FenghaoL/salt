#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
if [[ ! -d .venv ]]; then uv venv --python 3.10 .venv; fi
uv pip install --python .venv/bin/python -r requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python scripts/download_assets.py --repos
uv pip install --python .venv/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
uv pip install --python .venv/bin/python -e third_party/SimplerEnv/ManiSkill2_real2sim -e third_party/SimplerEnv 'numpy==1.26.4' 'sapien==2.2.2' 'gymnasium==0.29.1'
.venv/bin/python -m pytest -q
