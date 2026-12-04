#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
exec /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -u compare.py "$@"
