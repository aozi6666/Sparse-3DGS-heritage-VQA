#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
envdir=/root/autodl-tmp/VLMEvalKit/vlmeval_env
export PATH="$envdir/bin:/root/autodl-tmp/VLMEvalKit/ffmpeg_linux:$PATH" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CV_PREINFER_BIN="$envdir/bin/cv-preinfer" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p scratch
export TMPDIR="$PWD/scratch"
mode=${1:-qa}
"$envdir/bin/python" -u timing.py "$mode"
if [[ $mode == qa ]]; then "$envdir/bin/python" -u text_bench.py; fi
