# Matched HGR baseline

This adapter runs [Hypothesis Graph Refinement](https://github.com/chenpppx/Hypothesis_Graph_Refinement) with the same question order, start poses and 20-segment motion budget as the other active conditions. HGR uses RGB-D observations and its own perception models. Its environment is independent of the one used for G1–G4.

## Setup

Run these commands from the project root on Linux x86-64 with Conda, an NVIDIA GPU and a compatible driver. The environment file pins Python 3.9 and Habitat-Sim 0.2.5.

```bash
bash scripts/fetch-sources.sh hgr
conda create -y --prefix "$PWD/compare/envs/hgr" --file compare/configs/conda-explicit.txt
compare/envs/hgr/bin/python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
compare/envs/hgr/bin/python -m pip install -r compare/configs/requirements-hgr.txt psutil
compare/envs/hgr/bin/python -m pip install --no-deps ./compare/vendor/CLIP
compare/envs/hgr/bin/python -m pip check
mkdir -p compare/checkpoints
cp -n compare/configs/api.example.json compare/configs/api.json
```

Prepare the upstream detector, segmentation and OpenCLIP ViT-B-32 weights in `compare/checkpoints/`. The adapter expects `yolov8x-world.pt`, `sam_l.pt` and `open_clip_pytorch_model.bin`. CLIP also loads ViT-B/32 into `compare/cache/clip/` on first use.

Set the scene root to the directory containing `hm3d_annotated_basis.scene_dataset_config.json` and the scene folders. Select a compatible model and endpoint in the local API configuration. Keep the key in the shell environment. The inference calls may incur charges.

```bash
export HM3D_ROOT=/path/to/hm3d
read -rsp "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
```

Run the [matched baseline commands](../README.md#reproduction) from the same terminal. Each trial writes to the output directory you choose. The provided paths keep run data outside version control.
