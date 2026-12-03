#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ../../.venv-ddgs-vggt/bin/activate
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=output/kitchen4_sh_diagnosis_v1
extra=()
if [[ ${BOUNDARY_TRIAL:-0} == 1 ]]; then
  out=output/kitchen4_boundary_v1
  extra=(--band_weight 0.01)
fi
mkdir -p "$out"
exec 9>"$out/.lock"; flock -n 9 || exit 1
test ! -s "$out/diagnosis.json" || { echo "Results already exist in $out"; exit 0; }
tmp=$(mktemp -d "$PWD/$out/.model.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
common=(-s "$PWD/data/mip360/kitchen" -r 4 --sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_vggt_enhanced_4 --white_background -m "$tmp")
python -u train_gs.py "${common[@]}" --random_background --iterations 10000 --save_iterations 10000 --test_iterations 10000 --use_drop --drop_rate .2 --drop_schedule linear --drop_policy uniform "${extra[@]}" --port 0 >"$out/train.log" 2>&1
python -u render.py "${common[@]}" --iteration 10000 --skip_train --skip_all --not_generate_video --not_saveimages --refine_iters 0 --sh_diagnosis >"$out/eval.log" 2>&1
python - "$tmp/test/ours_10000/diagnosis.json" <<'PY'
import json,sys,statistics as st
rows=json.load(open(sys.argv[1]))
assert len(rows)==len({r['view'] for r in rows})==35
for key in ('sh2_psnr','sh1_psnr','sh2_lpips_standard','sh1_lpips_standard','mask_iou','sh2_fg_mse','sh1_fg_mse','sh2_bg_mse','sh1_bg_mse'):
    values=[r[key] for r in rows if r[key] is not None]
    print(key,st.mean(values) if values else None)
print("views with higher PSNR after disabling degree 2:",sum(r['sh1_psnr']>r['sh2_psnr'] for r in rows),"/",len(rows))
PY
mv "$tmp/test/ours_10000/diagnosis.json" "$out/diagnosis.json"

if [[ ${BOUNDARY_TRIAL:-0} == 1 ]]; then
python - "$out/diagnosis.json" <<'COMPARE'
import json, sys
from statistics import mean
def read(path):
    with open(path) as f:
        return {row["view"]: row for row in json.load(f)}
base = read("output/kitchen4_sh_diagnosis_v1/diagnosis.json")
new = read(sys.argv[1])
assert len(new) == 35 and new.keys() == base.keys()
for key in ("mask_iou", "sh2_psnr", "sh2_lpips_standard", "sh2_fg_mse", "sh2_bg_mse"):
    print(key, "delta", mean(new[v][key] - base[v][key] for v in new if new[v][key] is not None and base[v][key] is not None))
COMPARE
fi
