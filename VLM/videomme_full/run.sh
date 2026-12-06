#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
envdir=/root/autodl-tmp/VLMEvalKit/vlmeval_env
export PATH="$envdir/bin:/root/autodl-tmp/VLMEvalKit/ffmpeg_linux:$PATH"
export CV_PREINFER_BIN="$envdir/bin/cv-preinfer" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir -p results scratch logs
exec 9>results/run.lock
flock -n 9 || { echo 'Another full evaluation is active.'; exit 1; }
export TMPDIR="$PWD/scratch"
exec "$envdir/bin/python" -u runner.py "$@"
