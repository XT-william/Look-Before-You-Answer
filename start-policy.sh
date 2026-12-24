#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TORCH_HOME="$PWD/.cache/torch"
exec env/bin/python -m supernav.methods.localnav.server \
  --backend nomad --checkpoint "$PWD/checkpoints/learned-executor/ckpt_latest125.pt" \
  --host 127.0.0.1 --port 18914 --device cuda
