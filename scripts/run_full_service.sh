#!/usr/bin/env bash
# Own the pipeline through the user service manager, outside the invoking session scope.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT=salt-reproduction-full
# A user service does not inherit the calling shell's CUDA/graphics environment.
# Apply the existing host workaround only for the kernel version it matches.
if [[ -r "$HOME/use-nvidia-580159.sh" ]] && \
   [[ "$(awk '/NVRM version/ {print $8}' /proc/driver/nvidia/version 2>/dev/null)" == "580.159.03" ]]; then
  source "$HOME/use-nvidia-580159.sh"
fi
NVIDIA_ENV_ARGS=()
for name in LD_LIBRARY_PATH __GLX_VENDOR_LIBRARY_NAME __EGL_VENDOR_LIBRARY_FILENAMES \
  EGL_EXTERNAL_PLATFORM_CONFIG_DIRS __EGL_EXTERNAL_PLATFORM_CONFIG_DIRS GBM_BACKENDS_PATH \
  VK_ICD_FILENAMES VK_DRIVER_FILES VK_LAYER_PATH __NV_PRIME_RENDER_OFFLOAD NVIDIA_DRIVER_CAPABILITIES; do
  if [[ -v "$name" ]]; then NVIDIA_ENV_ARGS+=(--setenv="$name=${!name}"); fi
done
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
  --setenv=PYTHONUNBUFFERED=1 "${NVIDIA_ENV_ARGS[@]}" \
  "$ROOT/.venv/bin/python" -u "$ROOT/scripts/run_full.py"
systemctl --user show "$UNIT.service" --property=ActiveState --property=MainPID --property=ControlGroup
