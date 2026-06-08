#!/usr/bin/env bash
#SBATCH -J qwen3_5_9b_teleego_mcq_4choice_full
#SBATCH -p a100_global
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 72:00:00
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

export FORCE_QWENVL_VIDEO_READER=decord
export SERVICE_MCQ_TIMESTAMP_ROOT=/mnt/users/fengbailong-20250924/llm_service_timestamp

python -m lmms_eval \
  --model qwen3_5 \
  --model_args pretrained=./models/Qwen3.5-9B,max_num_frames=400,enable_thinking=False \
  --tasks teleego_service_mcq_timestamped_4choice_full \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen3.5-9B/teleego_mcq_timestamped_4choice_full
