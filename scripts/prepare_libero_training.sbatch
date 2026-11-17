#!/bin/bash
#SBATCH --job-name=libero90-prepare
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/libero90-prepare-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS=4
export WANDB_MODE=disabled
DATA_ROOT=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets
RUN_ROOT=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
if [ ! -f "$DATA_ROOT/libero90_train_statistics.json" ]; then
  python -u scripts/prepare_libero_stats.py --data-root "$DATA_ROOT" --output "$DATA_ROOT/libero90_train_statistics.json"
fi
python -u scripts/verify_libero_input.py --data-root "$DATA_ROOT" --statistics "$DATA_ROOT/libero90_train_statistics.json"
python -u scripts/train_libero_chain.py init --run-dir "$RUN_ROOT" --target-steps 150000 --batch-size 2 --grad-accum 128 --checkpoint-every 100 --max-segments 512
python -u scripts/train_libero_chain.py start --run-dir "$RUN_ROOT"
