#!/bin/bash
# Resources, time limit, signal margin and account are supplied by train_chain.py.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-user=bcsu@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
set -eo pipefail
cd /home/bcsu/cs595final/salt
export PYTHONPATH=/home/bcsu/cs595final/salt/external/vq_bet_official:/home/bcsu/cs595final/salt/external/openvla-mini
export PRISMATIC_DATA_ROOT=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets
export HF_HOME=/home/bcsu/.cache/huggingface
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TF_CPP_MIN_LOG_LEVEL=2
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
# exec preserves the batch PID: Slurm B:USR1 reaches this supervisor, which
# forwards it to the trainer after the trainer's signal handler is installed.
exec /home/bcsu/.venvs/salt-blackwell/bin/python -u scripts/train_bridge6400_lr5_chain.py segment --run-dir "$1" --segment-index "$2"
