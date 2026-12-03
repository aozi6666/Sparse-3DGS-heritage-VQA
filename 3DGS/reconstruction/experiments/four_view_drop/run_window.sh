#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT
cd "$(dirname "$0")/../.."
case "${1:-shift}" in
  shift) protocols=(shift4) ;;
  extend) protocols=(cycle6 cycle9) ;;
  *) echo 'usage: run_window.sh shift|extend [bonsai|garden]' >&2; exit 2 ;;
esac
scene=${2:-bonsai}
for protocol in "${protocols[@]}"; do
  for seed in 2 3; do
    echo "=== $scene / $protocol / seed $seed ==="
    bash experiments/four_view_drop/start.sh "$scene" "$seed" "$protocol"
  done
done
