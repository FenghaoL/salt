#!/bin/bash
#SBATCH --job-name=bridge-resume-input
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridge-resume-input-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
python -u scripts/verify_bridge_resume_input.py "$1"
