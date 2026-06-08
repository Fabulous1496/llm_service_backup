#!/usr/bin/env bash
#SBATCH -J qwen2_5_vl_7b_teleego_scq_fps1
#SBATCH -p a100_global
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 96:00:00
#SBATCH -o /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen2.5-VL-7B/teleego_scq_full_fps1_only/%x-%j.out
#SBATCH -e /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen2.5-VL-7B/teleego_scq_full_fps1_only/%x-%j.err

set -euo pipefail

cd /mnt/users/fengbailong-20250924
mkdir -p logs
mkdir -p /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen2.5-VL-7B/teleego_scq_full_fps1_only

echo "节点: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

source /mnt/public/apps/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/public/apps/miniconda3/envs/lmms-eval

echo "当前 Python: $(which python)"
python -V
conda info --envs

export FORCE_QWENVL_VIDEO_READER=decord
export SERVICE_SCQ_VIDEO_ROOT=/mnt/users/fengbailong-20250924/llm_service_timestamp/videos

python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=./models/Qwen2.5-VL-7B-Instruct,fps=1 \
  --tasks teleego_service_scq_full \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen2.5-VL-7B/teleego_scq_full_fps1_only
