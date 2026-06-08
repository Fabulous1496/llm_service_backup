#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/users/fengbailong-20250924"
ENV_PATH="/mnt/public/apps/miniconda3/envs/flash-vstream"
REPO_PATH="$ROOT/external/Flash-VStream/Flash-VStream-LLaVA"

export CONDA_PKGS_DIRS="$ROOT/.conda_pkgs_flash_vstream"
export PIP_CACHE_DIR="$ROOT/.cache/pip_flash_vstream"
export TMPDIR="$ROOT/tmp/flash_vstream_build"
export HF_HOME="$ROOT/.cache/huggingface_flash_vstream"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$TRANSFORMERS_CACHE"

source /mnt/public/apps/miniconda3/etc/profile.d/conda.sh

if [[ ! -x "$ENV_PATH/bin/python" ]]; then
  conda create -p "$ENV_PATH" python=3.10 -y
fi

conda activate "$ENV_PATH"

python -V
python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  --retries 10 \
  --timeout 120 \
  torch==2.0.1 \
  torchvision==0.15.2
python -m pip install \
  --retries 10 \
  --timeout 120 \
  "numpy<2" \
  transformers==4.31.0 \
  tokenizers==0.13.3 \
  accelerate==0.21.0 \
  sentencepiece==0.1.99 \
  einops==0.6.1 \
  einops-exts==0.0.4 \
  decord \
  pillow \
  requests \
  tqdm \
  safetensors \
  timm==0.6.13 \
  scikit-learn==1.2.2 \
  shortuuid
python -m pip install -e "$REPO_PATH" --no-deps

python - <<'PY'
import torch
import transformers
import decord
import flash_vstream

print("torch", torch.__version__, torch.version.cuda, "cuda_available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("decord", decord.__version__)
print("flash_vstream import ok")
PY
