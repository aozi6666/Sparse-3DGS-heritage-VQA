"""Validate paired schedules and summarize held-out render and coverage metrics."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def read_arm(path, n_test=35):
    items = json.loads((path/'views.json').read_text())
    views = {r['view']:r for r in items}
    with (path/'coverage.csv').open() as f:
        cycles = list(csv.DictReader(f))
    if len(views) != len(items) or len(views) != n_test or len(cycles) != 1000:
        raise ValueError(f'Incomplete evaluation: {path}')
    stats = {}
    for key in ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou'):
        stats[key] = mean(v[key] for v in items)
        if not math.isfinite(stats[key]):
            raise ValueError(f'Nonfinite {key}')
    for key in ('repeated_drop','total_drops','projected_multi','projected_missed',
                'contributing_multi','contributing_missed'):
        stats[key] = sum(int(r[key]) for r in cycles if r[key] != '')
    stats['contribution_probe_cycles'] = sum(r['contributing_multi'] != '' for r in cycles)
    if stats['contribution_probe_cycles'] != 40:
        raise ValueError('Missing contribution probes')
    for key in ('projected','contributing'):
        n = stats[key+'_multi']
        stats[key+'_miss_rate'] = stats[key+'_missed']/n if n else None
    return views, cycles, stats


def main(out, n_test=35, scene="kitchen", seed=0):
    a, ac, sa = read_arm(out/'A', n_test)
    f, fc, sf = read_arm(out/'F', n_test)
    if a.keys() != f.keys() or ac[-1]['schedule_sha256'] != fc[-1]['schedule_sha256']:
        raise ValueError('View sets or camera/background schedules differ')
    if sf['repeated_drop'] or sf['projected_missed'] or sf['contributing_missed']:
        raise ValueError('F violated complementary-mask constraint')
    report = dict(scene=scene, seed=seed, mask_seed=20261203+seed, test_views=n_test, A=sa,F=sf,F_minus_A={k:sf[k]-sa[k] for k in
                  ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou')},
                  F_higher_psnr_views=sum(f[k]['sh2_psnr']>a[k]['sh2_psnr'] for k in a),
                  schedule_sha256=fc[-1]['schedule_sha256'])
    data = json.dumps(report, indent=2, allow_nan=False)
    (out/'summary.tmp').write_text(data+'\n')
    (out/'summary.tmp').replace(out/'summary.json')
    print(data)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])) if len(sys.argv) > 2 else main(Path(sys.argv[1]))
