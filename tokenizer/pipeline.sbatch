#!/usr/bin/env bash
set -euo pipefail
exec "$1" -u "$2" stage "$3" "$4"
