#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
fetch_study_dependency() {
    local dest="$1" url="$2" version="$3"
    if [[ ! -e "$dest" ]]; then
        git clone --no-checkout "$url" "$dest"
        git -C "$dest" checkout --detach "$version"
    fi
    if [[ ! -e "$dest/.git" || "$(git -C "$dest" rev-parse HEAD)" != "$version" ]]; then
        echo "Check $dest. The study requires $version." >&2
        exit 1
    fi
}

case "${1:-habitat}" in
  habitat)
    fetch_study_dependency habitat-gs https://github.com/zju3dv/habitat-gs.git 83878813a9ceab815879150d4457ed9ccd0e218d
    git -C habitat-gs submodule update --init --recursive
    ;;
  hgr)
    fetch_study_dependency compare/Hypothesis_Graph_Refinement https://github.com/chenpppx/Hypothesis_Graph_Refinement.git 80d2c3a027ec0d7fcc9d1d201fa9a3e8ad4dde47
    fetch_study_dependency compare/vendor/CLIP https://github.com/ultralytics/CLIP.git 7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40
    ;;
  *) echo "Usage: bash scripts/fetch-sources.sh [habitat|hgr]" >&2; exit 2 ;;
esac
