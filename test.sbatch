#!/usr/bin/env bash
#SBATCH -J demo                 # 作业名
#SBATCH -p a100_global         # 分区：只用 /mnt 选 global；依赖本地盘选 local
#SBATCH --gres=gpu:1            # GPU 数量（建议显式写）
#SBATCH -c 8                    # CPU 核数
#SBATCH --mem=32G               # 内存
#SBATCH -t 02:00:00             # 时长：HH:MM:SS 或 D-HH:MM:SS（申请 GPU 必须写）
#SBATCH -o logs/%x-%j.out       # 标准输出日志（%x=作业名, %j=ID）
#SBATCH -e logs/%x-%j.err       # 错误日志

set -euo pipefail
mkdir -p logs

echo "节点: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
python3 -V

# python3 train.py ...