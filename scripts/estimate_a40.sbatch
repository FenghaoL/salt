#!/bin/bash
#SBATCH --job-name=salt-a40-pilot
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/a40-estimate-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB_MODE=disabled
hostname
nvidia-smi
python -u scripts/estimate_a40.py --stage minivla --tokenizer vq \
  --output "outputs/a40-estimate-${SLURM_JOB_ID}.json" "$@"
