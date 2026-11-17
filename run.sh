#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SALT_RUNNER_PYTHON:-python3}" "$REPO_ROOT/runner/cli.py" "$@"
