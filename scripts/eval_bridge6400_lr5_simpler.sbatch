#!/bin/bash
# One task per array element; serialize to limit course account usage.
#SBATCH --job-name=bridge6400-lr5-eval
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%1
#SBATCH --mail-user=bcsu@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridge6400-lr5-eval-%A_%a.log
set -eo pipefail
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB_MODE=disabled
# Pin this evaluation to the completed subset run; never select the old model.
python - <<'CHECK'
import json
from pathlib import Path
r=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_lr5_cosine_15k_screen3k')
status=json.loads((r/'status.json').read_text())
latest=json.loads((r/'latest.json').read_text())
if status.get('state')!='finished' or status.get('global_step')!=15000 or latest.get('global_step')!=15000:
    raise RuntimeError('Wait for completed 15000-step training and its final committed checkpoint before evaluation')
if latest['current'] != 'step-00015000-888888a2':
    raise RuntimeError('Unexpected final checkpoint')
print('FINAL_CHECKPOINT_READY',latest['current'],flush=True)
CHECK
hostname
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv,noheader
TASKS=(widowx_spoon_on_towel widowx_carrot_on_plate widowx_stack_cube widowx_put_eggplant_in_basket)
python -u scripts/eval_minivla_simpler.py \
    --tasks "${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}" \
    --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_lr5_cosine_15k_screen3k \
    --episodes-per-task 24 \
    --max-steps 150 \
    --policy-device cpu --dtype fp32 \
    --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge6400-lr5-cosine-15k-24-openloop8-h150-v2 \
    "$@"
