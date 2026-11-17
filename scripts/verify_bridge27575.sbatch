#!/bin/bash
#SBATCH --job-name=bridge27575-check
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/bcsu/cs595final/salt/logs/bridge27575-check-%j.log
set -eo pipefail
cd /home/bcsu/cs595final/salt
source scripts/env.sh
python -u scripts/verify_bridge27575.py
