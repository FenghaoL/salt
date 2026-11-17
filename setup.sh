#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SALT_SETUP_PYTHON:-python3}" "$REPO_ROOT/runner/setup.py" "$@"
