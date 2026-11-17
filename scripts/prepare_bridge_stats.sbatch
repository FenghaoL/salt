#!/bin/bash
#SBATCH --job-name=bridge-normalization
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridge-stats-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
python -u scripts/prepare_bridge_stats.py \
  --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets/bridge_train_statistics.json "$@"
