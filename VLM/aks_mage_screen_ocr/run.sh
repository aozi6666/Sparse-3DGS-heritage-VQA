#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=/root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/runtime" nice -n 15 "$py" -u experiment.py
if [[ "${1:-}" != --cpu ]]; then exec "$py" -u experiment.py --qa; fi
