#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source venv/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

nohup python train.py --config configs/config.yaml --epochs 50 > training.log 2>&1 &
echo "Training started (PID: $!)"
echo "Monitor: tail -f training.log"
