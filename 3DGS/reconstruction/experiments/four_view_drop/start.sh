#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ../../.venv-ddgs-vggt/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
scene=${1:-kitchen}
seed=${2:-0}
case "$scene" in kitchen|garden|bonsai) ;; *) echo "Unknown scene: $scene"; exit 2;; esac
[[ $seed =~ ^(0|[1-9][0-9]{0,8})$ ]] || { echo "Invalid seed"; exit 2; }
out="$PWD/output/${scene}4_four_view_drop_seed${seed}_v1"
if [[ $scene == kitchen && $seed == 0 ]]; then out="$PWD/output/kitchen4_four_view_drop_v1"; fi
n=4
arms=(prefix A F)
probe_args=()
case "${3:-standard}" in
  standard) ;;
  shift4|cycle6|cycle9)
    case "$3" in shift4) arms=(prefix A F shift);; cycle6) n=6;; cycle9) n=9;; esac
    out="$PWD/output/${scene}_${3}_seed${seed}_v1"
    probe_args=(--cycle_window) ;;
  history_F|history_G)
    out="$PWD/output/${scene}4_history_seed${seed}_v1"
    probe_args=(--cycle_weighted --cycle_history)
    arms=(prefix F)
    if [[ $3 == history_G ]]; then arms=(G); fi ;;
  weighted) out="$PWD/output/${scene}4_four_view_drop_seed${seed}_weighted_v2"; probe_args=(--cycle_weighted) ;;
  *) echo "Unknown protocol" >&2; exit 2 ;;
esac
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo "Experiment already running"; exit 1; }
if [[ -s "$out/summary.json" ]]; then cat "$out/summary.json"; exit 0; fi
data="$PWD/data/mip360/$scene"
python - "$data" "$n" <<'PY'
from pathlib import Path
import sys,torch
d=Path(sys.argv[1])
a,b=[list(map(int,(d/f).read_text().split())) for f in (f'sparse_{sys.argv[2]}.txt','sparse_test.txt')]
assert len(a)==len(set(a))==int(sys.argv[2]) and len(b)==len(set(b)) and len(b)>0 and set(a).isdisjoint(b)

if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
PY
ply="$data/visual_hull_vggt_enhanced_${n}.ply"
if [[ ! -s "$ply" && ( $scene == bonsai || $n != 4 ) ]]; then
  (
    flock 8
    if [[ ! -s "$ply" ]]; then
      prep=$(mktemp -d "$out/.init.XXXXXXXX")
      trap 'rm -rf -- "$prep"' EXIT
      python -u vggt_visual_hull_enhanced.py --selected_only --data_dir "$data" --sparse_id "$n" \
        --reso 4 --voxel_num 100 --vggt_quality_threshold 0.4 --vggt_enhancement_factor 0.2 \
        --not_vis --output_dir "$prep" 2>&1 | tee "$out/init.log"
      python - "$prep/$(basename "$ply")" <<'CHECK'
from plyfile import PlyData
import numpy as np,sys
v=PlyData.read(sys.argv[1])['vertex']
assert len(v.data)>0 and all(np.isfinite(v[k]).all() for k in ('x','y','z','red','green','blue'))
CHECK
      mv "$prep/$(basename "$ply")" "$ply"
    fi
  ) 8>"$data/.four_view_init.lock"
fi
[[ -s "$ply" ]] || { echo "Missing initialization: $ply"; exit 1; }
n_test=$(wc -w < "$data/sparse_test.txt")
fork="$out/fork$(( (6000+n-1)/n*n )).pt"
common=(-s "$data" -r 4 --sparse_view_num "$n" --sh_degree 2 --init_pcd_name "visual_hull_vggt_enhanced_${n}" --white_background)
for arm in "${arms[@]}"; do
  if [[ "$arm" == prefix && -s "$fork" ]] || [[ -s "$out/$arm/views.json" ]]; then continue; fi
  if [[ $arm == prefix && ${3:-standard} == history_F && -s "$out/F/views.json" ]]; then continue; fi
  run=$(mktemp -d "$out/.$arm.XXXXXXXX")
  tmp="$run/model"
  trap 'rm -rf -- "$tmp"' EXIT
  echo "Starting $arm: $run"
  python -u train_gs.py "${common[@]}" -m "$tmp" --random_background --iterations 10000 --test_iterations 10000 --save_iterations 10000 --use_drop --drop_rate .2 --drop_schedule linear --drop_policy uniform "${probe_args[@]}" --cycle_seed "$seed" --cycle_arm "$arm" --cycle_fork "$fork" --port 0 2>&1 | tee "$run/train.log"
  if [[ "$arm" != prefix ]]; then
    python -u render.py "${common[@]}" -m "$tmp" --iteration 10000 --skip_train --skip_all --not_generate_video --not_saveimages --refine_iters 0 --sh_diagnosis 2>&1 | tee "$run/eval.log"
    cp "$tmp/test/ours_10000/diagnosis.json" "$run/views.json"
    if [[ ${3:-standard} == history_* ]]; then cp "$tmp/history_pairs.csv" "$run/"; fi
    case "${3:-standard}" in
      shift4|cycle6|cycle9) cp "$tmp/rounds.csv" "$run/" ;;
      *) cp "$tmp/coverage.csv" "$run/"
         if [[ ${3:-standard} != standard ]]; then cp "$tmp/groups.csv" "$run/"; fi ;;
    esac
    cp "$tmp/cfg_args" "$run/"
  fi
  rm -rf -- "$tmp"
  trap - EXIT
  mv "$run" "$out/$arm"
done
if [[ ${3:-standard} == history_* ]]; then exit 0; fi
case "${3:-standard}" in
  shift4|cycle6|cycle9) python experiments/four_view_drop/window_report.py "$out" "$n" "$n_test" "$scene" "$seed" ;;
  *) python experiments/four_view_drop/report.py "$out" "$n_test" "$scene" "$seed" ;;
esac
rm -f -- "$fork"
