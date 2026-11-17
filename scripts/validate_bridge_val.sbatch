#!/bin/bash
#SBATCH --job-name=minivla-val
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=/home/bcsu/cs595final/salt/logs/minivla-val-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB_MODE=disabled
# srun delivers the pre-limit signal to the validation step. Aggregates are
# committed after each complete trajectory; resubmitting continues the scan.
srun python -u scripts/validate_bridge_val.py \
  --device cuda:0 --dtype fp32 --batch-size 2 --vq-reconstruction \
  --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-val6872-v100-fp32 \
  "$@"
