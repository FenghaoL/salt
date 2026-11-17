#!/usr/bin/env bash
set -euo pipefail
# Slurm copies this script to its spool directory. All paths are explicit arguments.
exec "$3" "$4" segment --run-dir "$1" --plan "$2"
