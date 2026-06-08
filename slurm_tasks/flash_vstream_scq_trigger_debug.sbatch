#!/usr/bin/env bash
#SBATCH -J flash_vstream_scq_trigger_debug
#SBATCH -p a100_global
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 02:00:00
#SBATCH --exclude=A100-0236-34600
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

cd /mnt/users/fengbailong-20250924
mkdir -p logs streaming_service_eval/debug_outputs

echo "节点: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

source /mnt/public/apps/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/public/apps/miniconda3/envs/flash-vstream

echo "当前 Python: $(which python)"
python -V

export HF_HOME=/mnt/users/fengbailong-20250924/.cache/huggingface_flash_vstream
export TRANSFORMERS_CACHE=${HF_HOME}/transformers
export HF_HUB_CACHE=${HF_HOME}/hub
export TMPDIR=/mnt/users/fengbailong-20250924/tmp/flash_vstream_scq_trigger
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_HUB_CACHE" "$TMPDIR"

python streaming_service_eval/debug_flash_vstream_caption.py \
  --model-path /mnt/users/fengbailong-20250924/models/Flash-VStream-7b \
  --video-path /mnt/users/fengbailong-20250924/Video_timestamp/egolife_service_scq/videos/egolife_service_scq_q1158_timestamped.mp4 \
  --output /mnt/users/fengbailong-20250924/streaming_service_eval/debug_outputs/flash_vstream_scq_trigger_q1158_${SLURM_JOB_ID}.json \
  --qa-path /mnt/users/fengbailong-20250924/Video_timestamp/egolife_service_scq/egolife_service_scq_timestamped_sample.json \
  --item-id 1158 \
  --sample-fps 2 \
  --max-frames 600 \
  --chunk-size 10 \
  --max-new-tokens 192 \
  --temperature 0 \
  --trigger-scq \
  --trigger-confidence \
  --confidence-threshold 0.6 \
  --force-final-choice
