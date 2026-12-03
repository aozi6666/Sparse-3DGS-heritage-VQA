#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ../../.venv-ddgs-vggt/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
case "${1:-audit}" in
  audit) modes=(audit) ;;
  optical) modes=(audit optical) ;;
  rerank) modes=(audit rerank) ;;
  compare) modes=(audit retained matched) ;;
  *) echo 'usage: start.sh [audit|compare|rerank|optical]' >&2; exit 2 ;;
esac
out="$PWD/output/kitchen4_retained_densification_v1"
data="$PWD/data/mip360/kitchen"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo 'Another experiment is running'; exit 1; }
python - "$data" <<'PY'
import sys, torch
from pathlib import Path
p=Path(sys.argv[1])
a,b=[list(map(int,(p/f).read_text().split())) for f in ('sparse_4.txt','sparse_test.txt')]
assert len(set(a))==len(a)==4 and len(set(b))==len(b)==35 and set(a).isdisjoint(b)
assert (p/'visual_hull_vggt_enhanced_4.ply').stat().st_size and torch.cuda.is_available()
PY
for mode in "${modes[@]}"; do
  if [[ -s "$out/$mode.done" ]]; then cat "$(cat "$out/$mode.done")/summary.json"; continue; fi
  run=$(mktemp -d "$out/$mode.XXXXXXXX")
  tmp=$(mktemp -d "$run/.model.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  extra=()
  if [[ $mode == matched ]]; then extra=(--observation_budget "$(cat "$out/retained.done")/windows.csv"); fi
  if [[ $mode == rerank ]]; then extra=(--observation_budget "$(cat "$out/audit.done")/windows.csv"); fi
  policy=uniform
  obs="$mode"
  if [[ $mode == optical ]]; then policy=late_optical; obs=audit; fi
  common=(-s "$data" -m "$tmp" -r 4 --sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_vggt_enhanced_4 --white_background)
  echo "Starting $mode: $run"
  start=$SECONDS
  python -u train_gs.py "${common[@]}" --random_background --iterations 10000 --save_iterations 10000 --test_iterations 10000 --port 0 --use_drop --drop_rate .2 --drop_schedule linear --drop_policy "$policy" --observation_mode "$obs" --observation_dir "$run" "${extra[@]}" >"$run/train.log" 2>&1
  elapsed=$((SECONDS-start))
  python -u render.py "${common[@]}" --iteration 10000 --skip_train --skip_all --not_generate_video --not_saveimages --refine_iters 0 --sh_diagnosis >"$run/eval.log" 2>&1
  cp "$tmp/test/ours_10000/diagnosis.json" "$run/views.json"
  cp "$tmp/cfg_args" "$run/"
  python - "$run" "$tmp" "$mode" "$elapsed" <<'PY'
import csv,json,sys,math
from pathlib import Path
from statistics import mean
r,model=map(Path,sys.argv[1:3])
views=json.loads((r/'views.json').read_text())
assert len(views)==len({v['view'] for v in views})==35
with (r/'windows.csv').open() as f: rows=list(csv.DictReader(f))
assert rows
with (model/'point_cloud/iteration_10000/point_cloud.ply').open('rb') as f:
    count=next(int(line.split()[-1]) for line in f if line.startswith(b'element vertex '))
result=dict(mode=sys.argv[3],training_seconds=int(sys.argv[4]),final_points=count,windows=len(rows))
for k in ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou'):
    result[k]=mean(v[k] for v in views)
    assert math.isfinite(result[k])
for k in ('projected','retained','dropped_nonzero','original_candidates','retained_candidates','equal_budget_swaps','retained_only_single','clones','splits'):
    result[k]=sum(int(row[k]) for row in rows)
if sys.argv[3] in ('matched','rerank'):
    result['unmatched_windows']=sum(any(r[k]!=r['target_'+k] for k in ('clones','splits')) for r in rows)
if sys.argv[3] in ('rerank','optical'):
    baseline = Path((r.parent/'audit.done').read_text().strip())
    a = {v['view']:v for v in json.loads((baseline/'views.json').read_text())}
    w = list(csv.DictReader((baseline/'windows.csv').open()))
    assert [row['step'] for row in rows] == [row['step'] for row in w]
    assert set(a)=={v['view'] for v in views}
    result['delta_vs_A'] = {k:mean(v[k]-a[v['view']][k] for v in views)
                            for k in ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou','sh2_fg_mse','sh2_bg_mse')}
    result['better_psnr_views'] = sum(v['sh2_psnr']>a[v['view']]['sh2_psnr'] for v in views)
report=json.dumps(result,indent=2)
(r/'summary.json').write_text(report+'\n')
print(report)
PY
  rm -rf -- "$tmp"
  trap - EXIT
  echo "$run" > "$out/$mode.done.tmp"
  mv "$out/$mode.done.tmp" "$out/$mode.done"
done
