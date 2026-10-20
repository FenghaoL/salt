#!/usr/bin/env bash
#SBATCH --job-name=salt-tokenizer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=salt-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
CONFIG="${1:-configs/salt_single_gpu.yaml}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
OUT=$(.venv/bin/python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["out"])' "$CONFIG")
ARGS=(--config "$CONFIG" --max-seconds 27000)
if [[ -f "$OUT/latest.pt" ]]; then ARGS+=(--resume "$OUT/latest.pt"); fi
.venv/bin/python scripts/train_tokenizer.py "${ARGS[@]}"
