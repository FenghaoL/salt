#!/bin/bash
# Initialize a new 15000-step subset run once, then submit/resume its finite chain.
set -eo pipefail
cd /home/bcsu/cs595final/salt
TRAIN_RUN=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_vq_minivla_15k
TRAIN_PY=/home/bcsu/.venvs/salt-blackwell/bin/python
if [ ! -f "$TRAIN_RUN/run.json" ]; then
  "$TRAIN_PY" scripts/train_bridge6400_chain.py init --run-dir "$TRAIN_RUN" --target-steps 15000 --batch-size 32 --grad-accum 4 --stop-before 600
fi
"$TRAIN_PY" scripts/train_bridge6400_chain.py resume --run-dir "$TRAIN_RUN"
