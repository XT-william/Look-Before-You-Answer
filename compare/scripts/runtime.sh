#!/usr/bin/env bash
# Source this file; keep all generated runtime files inside compare/.
HGR_COMPARE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MAMBA_ROOT_PREFIX="$HGR_COMPARE/mamba"
export CONDA_PKGS_DIRS="$HGR_COMPARE/cache/conda"
export PIP_CACHE_DIR="$HGR_COMPARE/cache/pip"
export XDG_CACHE_HOME="$HGR_COMPARE/cache"
export HF_HOME="$HGR_COMPARE/cache/huggingface"
export TORCH_HOME="$HGR_COMPARE/cache/torch"
export MPLCONFIGDIR="$HGR_COMPARE/cache/matplotlib"
export YOLO_CONFIG_DIR="$HGR_COMPARE/cache/ultralytics"
export NUMBA_CACHE_DIR="$HGR_COMPARE/cache/numba"
export CUDA_CACHE_PATH="$HGR_COMPARE/cache/cuda"
export __GL_SHADER_DISK_CACHE_PATH="$HGR_COMPARE/cache/nvidia_gl"
export TORCH_EXTENSIONS_DIR="$HGR_COMPARE/cache/torch_extensions"
export TRITON_CACHE_DIR="$HGR_COMPARE/cache/triton"
export TMPDIR="$HGR_COMPARE/tmp"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
export PATH="$HGR_COMPARE/envs/hgr/bin:$PATH"
export LD_LIBRARY_PATH="$HGR_COMPARE/envs/hgr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$__GL_SHADER_DISK_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
