#!/bin/bash
#SBATCH --job-name=tail-lr-widowx
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%1
#SBATCH --mail-user=bcsu@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/home/bcsu/cs595final/salt/logs/tail-lr-widowx-%A_%a.log
set -eo pipefail
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB_MODE=disabled
python -u scripts/eval_tail_lr_widowx.py --manifest "$1" --branch "$2" --task-index "${SLURM_ARRAY_TASK_ID}"
