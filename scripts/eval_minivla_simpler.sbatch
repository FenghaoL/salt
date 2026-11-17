#!/bin/bash
# One task per array element; serialize to limit course account usage.
#SBATCH --job-name=minivla-eval
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%1
#SBATCH --output=/home/bcsu/cs595final/salt/logs/minivla-eval-%A_%a.log
set -eo pipefail
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB_MODE=disabled
hostname
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv,noheader
TASKS=(widowx_spoon_on_towel widowx_carrot_on_plate widowx_stack_cube widowx_put_eggplant_in_basket)
python -u scripts/eval_minivla_simpler.py \
    --tasks "${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}" \
    --episodes-per-task 24 \
    --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-24-openloop8-h150-v2 \
    "$@"
