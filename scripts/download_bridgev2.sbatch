#!/bin/bash
#SBATCH --job-name=bridgev2-download
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridgev2-download-%j.log
set -euo pipefail
module load python/3.11.5
hostname
python -u /home/bcsu/cs595final/salt/scripts/download_bridgev2.py
