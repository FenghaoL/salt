#!/bin/bash
# Simulator check. Must use V100: SAPIEN fails on A40 nodes (driver 595).
#SBATCH --job-name=salt-verify
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/verify_%j.log
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
source /home/bcsu/cs595final/salt/scripts/env.sh
python /home/bcsu/cs595final/salt/scripts/verify_env.py
echo VERIFY_EXIT=$?
