#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT
cd "$(dirname "$0")/../.."
source ../../.venv-ddgs-vggt/bin/activate
for seed in 2 3; do
  for scene in garden bonsai; do
    echo "=== $scene / seed $seed ==="
    bash experiments/four_view_drop/start.sh "$scene" "$seed" weighted
  done
done
python experiments/four_view_drop/weighted_report.py
