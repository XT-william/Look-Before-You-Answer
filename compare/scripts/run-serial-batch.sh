#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
exec python -u "$HGR_COMPARE/scripts/run_serial_batch.py" "$@"
