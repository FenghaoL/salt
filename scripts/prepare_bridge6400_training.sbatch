#!/bin/bash
#SBATCH --job-name=bridge6400-prepare
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridge6400-prepare-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS=2
python -u scripts/verify_bridge6400.py
bash scripts/start_bridge6400.sh
