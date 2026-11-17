#!/bin/bash
# Resources, time limit, signal margin and account are supplied by train_chain.py.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mail-user=bcsu@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_CPP_MIN_LOG_LEVEL=2
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
# exec preserves the batch PID: Slurm B:USR1 reaches this supervisor, which
# forwards it to the trainer after the trainer's signal handler is installed.
exec python -u scripts/train_libero_chain.py segment --run-dir "$1" --segment-index "$2"
