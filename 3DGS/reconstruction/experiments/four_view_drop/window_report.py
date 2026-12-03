import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def main(out, n, n_test, scene, seed):
    arms = ['A','F','shift'] if n==4 else ['A','F']
    reference = None
    metrics = ('sh2_psnr','sh2_ssim','sh2_lpips_standard','mask_iou')
    split = ((6000+n-1)//n)*n
    result = dict(scene=scene, seed=seed, train_views=n, test_views=n_test, fork_step=split)
    for arm in arms:
        path = out/arm
        views = json.loads((path/'views.json').read_text())
        names = sorted(v['view'] for v in views)
        with (path/'rounds.csv').open() as f:
            rounds = list(csv.DictReader(f))
        tail = 10000-split
        if (len(set(names))!=len(names) or len(names)!=n_test or
            [int(r['cycle']) for r in rounds]!=list(range(math.ceil(tail/n))) or
            sum(int(r['slots']) for r in rounds)!=tail):
            raise ValueError(f'Incomplete arm {arm}')
        paired = names, rounds[-1]['schedule']
        if reference and paired != reference:
            raise ValueError('Camera/background or held-out views differ')
        reference = paired
        rows = [r for r in rounds if int(r['eligible'])]
        probes = [r for r in rows if int(r['probe'])]
        groups={}
        for k in range(1,n+1):
            cnt = sum(int(float(r[f'samples_{k}'])) for r in probes)
            lost = sum(int(float(r[f'missed_{k}'])) for r in probes)
            mass = sum(float(r[f'mass_{k}']) for r in probes)
            lost_mass = sum(float(r[f'missed_mass_{k}']) for r in probes)
            groups[k]=dict(samples=cnt, missed=lost, miss_rate=lost/cnt if cnt else None,
                           mass=mass, missed_mass=lost_mass, missed_mass_rate=lost_mass/mass if mass else None)
        protected_n = protected_missing = 0
        protected_mass = missing_mass = 0.
        for r in probes:
            for k in range(int(r['bound'])+1,n+1):
                protected_n += int(float(r[f'samples_{k}']))
                protected_missing += int(float(r[f'missed_{k}']))
                protected_mass += float(r[f'mass_{k}'])
                missing_mass += float(r[f'missed_mass_{k}'])
        if arm=='F' and protected_missing:
            raise ValueError('Contributing-view guarantee violated')
        denom=sum(int(r['projected']) for r in rows)
        missed=sum(int(r['projected_missed']) for r in rows)
        result[arm]=dict(metrics={k:mean(v[k] for v in views) for k in metrics},
                         eligible_rounds=len(rows), probe_rounds=len(probes),
                         above_bound=sum(int(r['above_bound']) for r in rows),
                         drop_rate=sum(int(r['drops']) for r in rows)/sum(n*int(r['points']) for r in rows),
                         projected_guaranteed_group_miss_rate=missed/denom if denom else None,
                         protected_samples=protected_n, protected_missed=protected_missing,
                         protected_miss_rate=protected_missing/protected_n if protected_n else None,
                         protected_missed_mass_rate=missing_mass/protected_mass if protected_mass else None,
                         by_contributing_views=groups)
        print(arm, 'drop rate',result[arm]['drop_rate'],'protected group miss rate',result[arm]['protected_miss_rate'])
    for control in ('A','shift') if n==4 else ('A',):
        delta={k: result['F']['metrics'][k]-result[control]['metrics'][k] for k in metrics}
        result['F_minus_'+control]=delta
        print('F minus',control,delta)
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(out/'summary.json')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
