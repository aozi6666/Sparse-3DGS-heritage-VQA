#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
wheel_dir=$(realpath "${1:?Pass the local directory containing the seven pinned wheels}")
manifest=$PWD/wheels.sha256
(cd "$wheel_dir" && sha256sum -c "$manifest")
mapfile -t names < <(awk '{print $2}' "$manifest")
files=()
for name in "${names[@]}";do files+=("$wheel_dir/$name");done
/root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/python -m venv .ocr-env
.ocr-env/bin/pip install --no-index --no-deps --target runtime "${files[@]}"
