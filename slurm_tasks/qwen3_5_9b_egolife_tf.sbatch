#!/usr/bin/env bash
#SBATCH -J qwen3_5_9b_egolife_tf                 # 作业名
#SBATCH -p a100_global      # 分区：只用 /mnt 选 global；依赖本地盘选 local
#SBATCH --gres=gpu:2            # GPU 数量（建议显式写）
#SBATCH -c 16                  # CPU 核数
#SBATCH --mem=140G               # 内存
#SBATCH -t 72:00:00             # 时长：HH:MM:SS 或 D-HH:MM:SS（申请 GPU 必须写）
#SBATCH -o logs/%x-%j.out       # 标准输出日志（%x=作业名, %j=ID）
#SBATCH -e logs/%x-%j.err       # 错误日志

set -euo pipefail
cd /mnt/users/fengbailong-20250924
mkdir -p logs
mkdir -p /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen3.5-9B/tf

export HF_HOME=/mnt/users/fengbailong-20250924/.cache/huggingface_lmms_eval
export TRANSFORMERS_CACHE=${HF_HOME}/transformers
export HF_HUB_CACHE=${HF_HOME}/hub
export HF_DATASETS_CACHE=/mnt/users/fengbailong-20250924/.cache/hf_datasets_lmms_eval
export LMMS_EVAL_DATASETS_CACHE=/mnt/users/fengbailong-20250924/.cache/lmms_eval_datasets
export TMPDIR=/mnt/users/fengbailong-20250924/.cache/tmp
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$LMMS_EVAL_DATASETS_CACHE" "$TMPDIR"

echo "节点: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

source /mnt/public/apps/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/public/apps/miniconda3/envs/lmms-eval

echo "当前 Python: $(which python)"
python -V
conda info --envs

export FORCE_QWENVL_VIDEO_READER=decord
export SERVICE_TF_VIDEO_ROOT=/mnt/users/fengbailong-20250924/llm_service_timestamp/videos


python -m lmms_eval \
  --model qwen3_5 \
  --model_args pretrained=./models/Qwen3.5-9B,fps=1,enable_thinking=False\
  --tasks egolife_service_tf \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen3.5-9B/tf
