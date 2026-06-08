#!/usr/bin/env bash
#SBATCH -J flash_vstream_scq_conf_5
#SBATCH -p a100_global
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 06:00:00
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
export TMPDIR=/mnt/users/fengbailong-20250924/tmp/flash_vstream_scq_conf_5
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_HUB_CACHE" "$TMPDIR"

QA_PATH=/mnt/users/fengbailong-20250924/Video_timestamp/egolife_service_scq/egolife_service_scq_timestamped_sample.json
VIDEO_DIR=/mnt/users/fengbailong-20250924/Video_timestamp/egolife_service_scq/videos
OUT_DIR=/mnt/users/fengbailong-20250924/streaming_service_eval/debug_outputs
MODEL_PATH=/mnt/users/fengbailong-20250924/models/Flash-VStream-7b

for ITEM_ID in 1459 899 272 1108 24; do
  echo "==== running SCQ ${ITEM_ID} ===="
  python streaming_service_eval/debug_flash_vstream_caption.py \
    --model-path "$MODEL_PATH" \
    --video-path "${VIDEO_DIR}/egolife_service_scq_q${ITEM_ID}_timestamped.mp4" \
    --output "${OUT_DIR}/flash_vstream_scq_confidence_q${ITEM_ID}_${SLURM_JOB_ID}.json" \
    --qa-path "$QA_PATH" \
    --item-id "$ITEM_ID" \
    --sample-fps 2 \
    --max-frames 600 \
    --chunk-size 10 \
    --max-new-tokens 192 \
    --temperature 0 \
    --trigger-scq \
    --trigger-confidence \
    --confidence-threshold 0.6 \
    --force-final-choice
done
