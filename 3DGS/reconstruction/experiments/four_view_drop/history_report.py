"""Prospective gate on training-camera probes; held-out image scores are read only afterwards."""
import csv
import json
import sys
from pathlib import Path

from report import read_arm
from weighted_report import summarize

OUT = Path('output')
SCENES = ('bonsai','garden')
SEEDS = (2,3)


def ratio(a,b):
    return a/b if b else None


def run_path(scene,seed):
    return OUT/f'{scene}4_history_seed{seed}_v1'


def persistence(path):
    with (path/'history_pairs.csv').open() as f:
        rows=list(csv.DictReader(f))
    if [int(r['step']) for r in rows] != list(range(6008,10001,100)):
        raise ValueError(f'Incomplete adjacent probes in {path}')
    sums={k:sum(float(r[k]) for r in rows) for k in rows[0] if k!='step'}
    precision=ratio(sums['exact'],sums['predicted'])
    mass_recall=ratio(sums['exact_mass'],sums['actual_mass'])
    share=ratio(sums['actual_mass'],sums['total_mass'])
    return dict(pairs=len(rows),predicted=int(sums['predicted']),exact=int(sums['exact']),
                same_dominant_rate=ratio(sums['same_dominant'],sums['predicted']),
                same_sole_rate=ratio(sums['same_sole'],sums['predicted']),
                exact_precision=precision,target_mass_recall=mass_recall,target_mass_share=share,
                passes=bool(sums['predicted'] and precision>=.8 and (mass_recall or 0)>=.5 and (share or 0)>=.01))


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)


def main():
    folder=OUT/'four_view_history'
    folder.mkdir(exist_ok=True)
    gates={f'{s}_{n}':persistence(run_path(s,n)/'F') for s in SCENES for n in SEEDS}
    passed=all(gates[f'bonsai_{n}']['passes'] for n in SEEDS)
    save(folder/'forecast.json',dict(run_G=passed,probes=gates))
    print(json.dumps(gates,indent=2))
    if sys.argv[1]=='gate':
        return 0 if passed else 3
    if not passed:
        raise ValueError('Forecast gate failed')
    for scene in SCENES:
        for seed in SEEDS:
            path=run_path(scene,seed)
            arms={}
            for arm in ('F','G'):
                arms[arm]=read_arm(path/arm,len((Path('data/mip360')/scene/'sparse_test.txt').read_text().split()))
            f,fc,fs=arms['F']
            g,gc,gs=arms['G']
            if set(f)!=set(g) or fc[-1]['schedule_sha256']!=gc[-1]['schedule_sha256']:
                raise ValueError('Unpaired schedules')
            reports={}
            for arm,cycles,stats in [('F',fc,fs),('G',gc,gs)]:
                if stats['repeated_drop'] or stats['contributing_missed'] or stats['projected_missed']:
                    raise ValueError(f'{arm}: complementarity violated')
                totals={}
                for r in cycles:
                    for i in range(4):
                        c=r[f'camera_{i}']
                        d,n=totals.get(c,(0,0))
                        totals[c]=d+int(r[f'drops_{i}']),n+int(r['points'])
                reports[arm]=dict(metrics=stats,per_camera_drop={c:d/n for c,(d,n) in totals.items()},
                                  single_view=summarize(path/arm,arm)[0],forecast=persistence(path/arm))
            delta={k:gs[k]-fs[k] for k in ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou')}
            save(path/'summary.json',dict(scene=scene,seed=seed,**reports,G_minus_F=delta))
            print(scene,seed,'G-F',delta)
    return 0


if __name__=='__main__':
    sys.exit(main())
