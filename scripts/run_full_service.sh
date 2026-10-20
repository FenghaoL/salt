#!/usr/bin/env bash
# Own the pipeline through the user service manager, outside the invoking session scope.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT=salt-reproduction-full
mkdir -p "$ROOT/artifacts/full"
if systemctl --user is-active --quiet "$UNIT.service"; then
  echo "$UNIT.service is already running"
  exit 0
fi
systemd-run --user --unit="$UNIT" --collect \
  --description='SALT full reproduction pipeline' \
  --property="WorkingDirectory=$ROOT" \
  --property="StandardOutput=append:$ROOT/artifacts/full/supervisor.log" \
  --property="StandardError=append:$ROOT/artifacts/full/supervisor.log" \
  --property=TimeoutStopSec=180 --property=KillMode=mixed \
  --setenv=PYTHONUNBUFFERED=1 \
  "$ROOT/.venv/bin/python" -u "$ROOT/scripts/run_full.py"
systemctl --user show "$UNIT.service" --property=ActiveState --property=MainPID --property=ControlGroup
