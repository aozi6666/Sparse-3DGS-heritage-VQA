#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/../runtime" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec nice -n 15 /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -u audit.py "$@"
