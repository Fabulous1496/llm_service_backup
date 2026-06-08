#!/usr/bin/env bash
#SBATCH -J qwen2_5_Omni_7b_egolife_mcq_test                 # 作业名
#SBATCH -p a100_global      # 分区：只用 /mnt 选 global；依赖本地盘选 local
#SBATCH --gres=gpu:3            # GPU 数量（建议显式写）
#SBATCH -c 16                  # CPU 核数
#SBATCH --mem=240G               # 内存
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
export HF_ENDPOINT=https://hf-mirror.com

python -m lmms_eval \
  --model qwen2_5_omni \
  --model_args pretrained=./models/Qwen2.5-Omni-7B,max_num_frames=100 \
  --tasks egolife_service_mcq \
  --batch_size 1 \
  --log_samples \
  --output_path /mnt/users/fengbailong-20250924/test \
  --limit 5