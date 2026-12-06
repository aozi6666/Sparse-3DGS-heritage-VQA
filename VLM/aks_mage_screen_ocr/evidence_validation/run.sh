#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python
if (( $# )); then exec nice -n 15 "$py" -u study.py "$@"; fi
nice -n 15 "$py" -u study.py prepare
exec nice -n 15 "$py" -u study.py memory
