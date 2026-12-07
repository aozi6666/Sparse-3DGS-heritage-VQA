#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results logs
exec 8>results/resume.lock
flock -n 8 || { echo "A resume job is already active."; exit 1; }
echo "Waiting for the CPU frame audit, then resuming verified predictions."
flock -x results/run.lock /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -u audit_seek.py
exec bash run.sh qa
