#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
GO=$PWD
source "$GO/../../.venv-ddgs-vggt/bin/activate"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
D="$GO/data/mip360/kitchen"; S=${DROP_SCHEDULE:-linear}
case "$S" in linear|cosine|constant) ;; *) exit 2;; esac
common=(-s "$D" -r 4 --sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_vggt_enhanced_4 --white_background)
out="$GO/output/kitchen4_shape_vs_uniform_${S}_v1"
python - "$D" <<'PY'
from pathlib import Path
import sys
d=Path(sys.argv[1])
a,b=[list(map(int,(d/f).read_text().split())) for f in ('sparse_4.txt','sparse_test.txt')]
assert len(set(a))==4 and b and not set(a)&set(b)
assert (d/'visual_hull_vggt_enhanced_4.ply').stat().st_size>0
print('paired views',a,'test',len(b))
PY
mkdir -p "$out"
exec 9>"$out/.lock"; flock -n 9 || exit 1
variant=${DROP_VARIANT:-shape}
case "$variant" in shape|weak_sh) ;; *) exit 2;; esac
for method in uniform "$variant"; do
  policy="$method"
  extra=()
  if [[ "$method" == weak_sh ]]; then
    policy=uniform
    extra=(--weak_sh_weight 0.01)
  fi
  test ! -s "$out/$method.json" || continue
  tmp=$(mktemp -d "$out/.model.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  python -u train_gs.py "${common[@]}" -m "$tmp" --random_background --iterations 10000 --save_iterations 10000 --test_iterations 10000 --use_drop --drop_rate .2 --drop_schedule "$S" --drop_policy "$policy" "${extra[@]}" --port 0 >"$out/$method.train.log" 2>&1
  python -u render.py "${common[@]}" -m "$tmp" --iteration 10000 --skip_train --skip_all --not_generate_video --not_saveimages --refine_iters 0 >"$out/$method.eval.log" 2>&1
  cp "$tmp/test/ours_10000/results.json" "$out/$method.tmp"
  python -c 'import json,math,sys; d=json.load(open(sys.argv[1]));assert all(math.isfinite(d[k]) for k in ("PSNR","SSIM","LPIPS"))' "$out/$method.tmp"
  mv "$out/$method.tmp" "$out/$method.json"
  rm -rf -- "$tmp"; trap - EXIT
done
python - "$out" "$variant" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);a,b=[json.loads((p/(m+'.json')).read_text()) for m in ('uniform',sys.argv[2])]
for k in ('PSNR','SSIM','LPIPS'): print(f'{k}: uniform={a[k]:.6f} {sys.argv[2]}={b[k]:.6f} delta={b[k]-a[k]:+.6f}')
PY
