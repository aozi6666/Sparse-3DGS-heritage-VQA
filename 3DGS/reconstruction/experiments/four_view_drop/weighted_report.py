"""Aggregate probe numerators and denominators, retaining scene/seed/arm."""
import csv
import json
import math
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ratio(x, y):
    return x/y if y else None


def summarize(arm_dir, arm):
    raw = read(arm_dir/'groups.csv')
    probes = {int(r['step']): r for r in read(arm_dir/'coverage.csv') if r['contributing_multi']}
    expected = {(step, k) for step in probes for k in range(1, 5)}
    if len(probes)!=40 or len(raw)!=len(expected) or {(int(r['step']),int(r['k'])) for r in raw}!=expected:
        raise ValueError(f'Incomplete probe groups: {arm_dir}')
    for step, ref in probes.items():
        multi = [r for r in raw if int(r['step'])==step and int(r['k'])>=2]
        for key, old in [('samples','contributing_multi'),('missed','contributing_missed')]:
            if sum(int(r[key]) for r in multi)!=int(ref[old]):
                raise ValueError(f'Probe mismatch at {step}')
    rows=[]
    for k in range(1,5):
        part=[r for r in raw if int(r['k'])==k]
        counts={key:sum(int(r[key]) for r in part) for key in ('samples','missed','high_samples','high_missed')}
        weights={key:math.fsum(float(r[key]) for r in part) for key in ('mass','dropped_mass','missed_mass','high_missed_mass')}
        if not all(math.isfinite(v) and v>=0 for v in weights.values()):
            raise ValueError('Invalid weight')
        if arm=='F' and k>=2 and counts['missed']:
            raise ValueError('Complementary coverage violation')
        rows.append(dict(k=k,**counts,**weights,
                         miss_rate=ratio(counts['missed'],counts['samples']),
                         high_miss_rate=ratio(counts['high_missed'],counts['high_samples']),
                         fully_missed_mass_fraction=ratio(weights['missed_mass'],weights['mass']),
                         dropped_mass_fraction=ratio(weights['dropped_mass'],weights['mass'])))
    total=sum(r['mass'] for r in rows)
    for r in rows:
        r['fully_missed_fraction_of_all_mass']=ratio(r['missed_mass'],total)
        r['high_fully_missed_fraction_of_all_mass']=ratio(r['high_missed_mass'],total)
    return rows


def write(path, rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__=='__main__':
    base=Path('output')
    group_rows, quality=[],[]
    for scene in ('garden','bonsai'):
        for seed in (1,2,3):
            suffix='v1' if seed==1 else 'weighted_v2'
            path=base/f'{scene}4_four_view_drop_seed{seed}_{suffix}'
            summary=json.loads((path/'summary.json').read_text())
            quality.append(dict(scene=scene,seed=seed,**summary['F_minus_A'],
                                F_higher_psnr_views=summary['F_higher_psnr_views'],views=summary['test_views']))
            if seed!=1:
                for arm in ('A','F'):
                    group_rows.extend(dict(scene=scene,seed=seed,arm=arm,**r)
                                      for r in summarize(path/arm,arm))
    out=base/'four_view_weighted_multiseed'
    out.mkdir(exist_ok=True)
    write(out/'coverage_by_group.csv',group_rows)
    write(out/'paired_quality.csv',quality)
    for r in quality:
        print(f"{r['scene']} seed {r['seed']}   F-A PSNR {r['sh2_psnr']:+.4f}   LPIPS {r['sh2_lpips_standard']:+.6f}")
    print(f'Results: {out.resolve()}')
