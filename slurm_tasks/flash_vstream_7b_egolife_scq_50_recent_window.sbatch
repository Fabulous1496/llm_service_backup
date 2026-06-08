#!/usr/bin/env bash
#SBATCH -J flash_vstream_7b_egolife_scq_50_recent
#SBATCH -p a100_global
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --exclude=A100-0236-34600
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

cd /mnt/users/fengbailong-20250924
mkdir -p logs

echo "节点: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

source /mnt/public/apps/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/public/apps/miniconda3/envs/lmms-eval

echo "当前 Python: $(which python)"
python -V
conda info --envs

export PYTHONPATH=/mnt/users/fengbailong-20250924/lmms-eval:${PYTHONPATH:-}
export SERVICE_SCQ_TIMESTAMP_ROOT=/mnt/users/fengbailong-20250924/Video_timestamp
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/users/fengbailong-20250924/.cache/huggingface_flash_vstream
export TRANSFORMERS_CACHE=${HF_HOME}/transformers
export HF_HUB_CACHE=${HF_HOME}/hub
export HF_DATASETS_CACHE=/mnt/users/fengbailong-20250924/.cache/hf_datasets_flash_vstream
export LMMS_EVAL_DATASETS_CACHE=/mnt/users/fengbailong-20250924/.cache/lmms_eval_datasets_flash_vstream
export TMPDIR=/mnt/users/fengbailong-20250924/tmp/flash_vstream_eval
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$LMMS_EVAL_DATASETS_CACHE" "$TMPDIR"

python -m lmms_eval \
  --model streaming_external \
  --model_args runner=/mnt/users/fengbailong-20250924/streaming_service_eval/runners/flash_vstream_runner.py,python=/mnt/public/apps/miniconda3/envs/flash-vstream/bin/python,model_path=/mnt/users/fengbailong-20250924/models/Flash-VStream-7b,stream_fps=1,tick_seconds=10,persistent_runner=true,tmp_dir=/mnt/users/fengbailong-20250924/streaming_service_eval/tmp_flash_vstream_scq_50_recent_window,timeout=0 \
  --tasks egolife_service_scq_timestamped_recent_window \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/lmms_eval_outputs/Flash-VStream-7b/scq_timestamped_50_recent_window
