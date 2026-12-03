#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/../runtime" nice -n 15 "$py" -u prepare.py
if [[ "${1:-}" == --check ]]; then
  export CUDA_VISIBLE_DEVICES=''
  exec nice -n 15 "$py" -u evaluate.py --check
fi
exec "$py" -u evaluate.py
