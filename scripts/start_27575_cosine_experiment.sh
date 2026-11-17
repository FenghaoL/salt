#!/bin/bash
set -eo pipefail
cd /home/bcsu/cs595final/salt
EXPERIMENT_ROOT=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_cosine_tail_15k
EXPERIMENT_PY=/home/bcsu/.venvs/salt-blackwell/bin/python
if [ ! -f "$EXPERIMENT_ROOT/experiment.json" ]; then
  "$EXPERIMENT_PY" scripts/train_27575_cosine_experiment.py init --root "$EXPERIMENT_ROOT"
fi
"$EXPERIMENT_PY" scripts/train_27575_cosine_experiment.py start --root "$EXPERIMENT_ROOT"
