#!/bin/bash
#SBATCH --job-name=salt-vtrain
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/vtrain_%j.log
source /home/bcsu/cs595final/salt/scripts/env.sh
python /home/bcsu/cs595final/salt/scripts/verify_train.py
echo VERIFY_EXIT=$?
