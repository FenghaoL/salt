#!/bin/bash
#SBATCH --job-name=minivla-rtx6000-speed
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --mail-user=bcsu@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/blackwell-speed-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
export PYTHONPATH=/home/bcsu/cs595final/salt/external/vq_bet_official:/home/bcsu/cs595final/salt/external/openvla-mini
export PRISMATIC_DATA_ROOT=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets
export HF_HOME=/home/bcsu/.cache/huggingface
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
/home/bcsu/.venvs/salt-blackwell/bin/python -u scripts/benchmark_blackwell.py
