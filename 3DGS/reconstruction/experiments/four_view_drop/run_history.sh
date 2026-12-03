#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT
cd "$(dirname "$0")/../.."
source ../../.venv-ddgs-vggt/bin/activate
mkdir -p output/four_view_history
exec 8>output/four_view_history/.lock
flock -n 8 || { echo "History experiment already running"; exit 1; }
for scene in bonsai garden; do
  for seed in 2 3; do
    bash experiments/four_view_drop/start.sh "$scene" "$seed" history_F
  done
done
if python experiments/four_view_drop/history_report.py gate; then
  for scene in bonsai garden; do
    for seed in 2 3; do
      bash experiments/four_view_drop/start.sh "$scene" "$seed" history_G
    done
  done
  python experiments/four_view_drop/history_report.py compare
else
  code=$?
  if [[ $code != 3 ]]; then exit "$code"; fi
  echo 'Forecast criterion not met; stopped after F.'
fi
for scene in bonsai garden; do
  for seed in 2 3; do rm -f "output/${scene}4_history_seed${seed}_v1/fork6000.pt"; done
done
