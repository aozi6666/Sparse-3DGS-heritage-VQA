#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>run.lock
flock -n 8 || { echo 'Full OCR evaluation already running.'; exit 1; }
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/../runtime" nice -n 15 "$py" -u full.py cpu
exec "$py" -u full.py qa
