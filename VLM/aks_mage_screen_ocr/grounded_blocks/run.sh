#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
stage=${1:-cpu}
if [[ "$stage" == cpu ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -u run.py "$stage"
