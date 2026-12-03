#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
exec /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -u replay.py
