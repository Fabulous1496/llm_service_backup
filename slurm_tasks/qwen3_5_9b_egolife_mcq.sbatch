#!/usr/bin/env bash
#SBATCH -J qwen3_5_9b_egolife_mcq                 # 作业名
#SBATCH -p a100_global      # 分区：只用 /mnt 选 global；依赖本地盘选 local
#SBATCH --gres=gpu:2            # GPU 数量（建议显式写）
#SBATCH -c 16                  # CPU 核数
#SBATCH --mem=128G               # 内存
#SBATCH -t 72:00:00             # 时长：HH:MM:SS 或 D-HH:MM:SS（申请 GPU 必须写）
#SBATCH -o logs/%x-%j.out       # 标准输出日志（%x=作业名, %j=ID）
#SBATCH -e logs/%x-%j.err       # 错误日志

set -euo pipefail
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


python -m lmms_eval \
  --model qwen3_5 \
  --model_args pretrained=./models/Qwen3.5-9B,max_num_frames=400,enable_thinking=False \
  --tasks egolife_service_mcq \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/lmms_eval_outputs/Qwen3.5-9B/mcq