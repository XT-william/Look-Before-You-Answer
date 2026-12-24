#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PATH="$project_root/env/bin:/usr/local/cuda/bin:$PATH"
export PIP_CACHE_DIR="$project_root/.cache/pip"
export TMPDIR="$project_root/.cache/tmp"
mkdir -p "$TMPDIR" "$project_root/wheels"

python -m pip install 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121' \
  'torchaudio==2.5.1+cu121' --index-url https://download.pytorch.org/whl/cu121
# 3.27.9 compiled successfully, but its WHEEL has a blank line before Tag headers,
# causing current pip check to reject it. Use the corrected 3.31.10 distribution.
python -m pip install 'cmake==3.31.10' ninja scikit-build-core pybind11 scipy
python -m pip install --no-build-isolation chumpy

export HABITAT_WITH_CUDA=ON
export HABITAT_WITH_BULLET=OFF
export HABITAT_BUILD_GUI_VIEWERS=OFF
export CMAKE_BUILD_PARALLEL_LEVEL=2
python -m pip wheel --no-build-isolation --no-deps ./habitat-gs \
  --config-settings=cmake.build-type=Release \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=86 \
  --wheel-dir "$project_root/wheels"
python -m pip install "$project_root"/wheels/habitat_gs-*.whl
python -m pip check
