"""Four-view no-Drop, independent Drop and complementary Drop controls."""
import argparse
import csv
import fcntl
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev

from report import read_arm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output' / 'four_view_drop_controls_v1'
KEYS = ('sh2_psnr', 'sh2_ssim', 'sh2_lpips_standard', 'mask_iou')


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def budget(path):
    with path.open() as f:
        rounds = list(csv.DictReader(f))
    steps = [int(row['step']) for row in rounds]
    if steps != list(range(6004, 10001, 4)):
        raise ValueError(f'Incomplete rounds in {path}')
    trials = dropped = 0
    expected = 0.
    for row, end in zip(rounds, steps):
        points = int(row['points'])
        count = int(row['total_drops'])
        if points <= 0 or not 0 <= count <= 4 * points:
            raise ValueError(f'Invalid round at {path}:{end}')
        trials += 4 * points
        dropped += count
        expected += points * sum(.2 * step / 10000 for step in range(end-3, end+1))
    return dict(opportunities=trials, drops=dropped, actual=dropped/trials, expected=expected/trials)


def audit():
    rows = []
    for scene in ('garden', 'bonsai'):
        for seed in (1, 2, 3):
            suffix = 'v1' if seed == 1 else 'weighted_v2'
            base = ROOT/'output'/f'{scene}4_four_view_drop_seed{seed}_{suffix}'
            for arm in ('A','F'):
                rows.append(dict(scene=scene, seed=seed, arm=arm, **budget(base/arm/'coverage.csv')))
    write_csv(OUT/'archived_rates.csv', rows)
    rates = [r['actual']*100 for r in rows]
    print(f'Archived rates ({len(rows)} arms): {min(rates):.5f}% to {max(rates):.5f}%', flush=True)


def run_arm(folder, scene, seed, arm, fork):
    dest = folder/arm
    if dest.is_dir():
        return
    data = ROOT/'data/mip360'/scene
    common = ['-s', str(data), '-r', '4', '--sparse_view_num', '4', '--sh_degree', '2',
              '--init_pcd_name', 'visual_hull_vggt_enhanced_4', '--white_background']
    with tempfile.TemporaryDirectory(prefix='work-', dir=folder) as tmp:
        work = Path(tmp)
        model = work/'model'
        common += ['-m', str(model)]
        args = ['--random_background','--iterations','10000','--test_iterations','10000',
                '--save_iterations','10000','--port','0','--cycle_seed',str(seed),'--paired_camera_background']
        if arm != 'off':
            policy = 'A' if arm == 'A_repeat' else arm
            args += ['--use_drop','--drop_schedule','linear','--drop_rate','0.2',
                     '--cycle_arm',policy,'--cycle_fork',str(fork)]
        print(f'{scene} seed {seed} / {arm}', flush=True)
        subprocess.run([sys.executable,'-u','train_gs.py',*common,*args],cwd=ROOT,check=True)
        result = work/'result'
        result.mkdir()
        shutil.copy(model/'input_schedule.sha256', result)
        if arm != 'prefix':
            subprocess.run([sys.executable,'-u','render.py',*common,'--iteration','10000',
                            '--skip_train','--skip_all','--not_generate_video','--not_saveimages',
                            '--refine_iters','0','--sh_diagnosis'],cwd=ROOT,check=True)
            shutil.copy(model/'test/ours_10000/diagnosis.json', result/'views.json')
            if arm != 'off':
                shutil.copy(model/'coverage.csv', result)
        result.rename(dest)


def experiment(scene, seed):
    folder = OUT/f'{scene}_seed{seed}'
    folder.mkdir(exist_ok=True)
    fork = folder/'fork6000.pt'
    arms = ['off','A','F']
    if scene == 'bonsai' and seed == 3:
        arms.append('A_repeat')
    for arm in ['prefix', *arms]:
        run_arm(folder, scene, seed, arm, fork)
    if len({(folder/a/'input_schedule.sha256').read_text() for a in ['prefix', *arms]}) != 1:
        raise ValueError('Mismatched camera/background schedules')
    n_test = len((ROOT/'data/mip360'/scene/'sparse_test.txt').read_text().split())
    metrics, rows, diffs = {}, [], []
    views = None
    tail_hashes = set()
    for arm in arms:
        path = folder/arm
        items = json.loads((path/'views.json').read_text())
        ids = {item['view'] for item in items}
        if len(items) != n_test or len(ids) != n_test or (views is not None and ids != views):
            raise ValueError(f'Unpaired evaluation at {path}')
        views = ids
        metrics[arm] = {k:mean(item[k] for item in items) for k in KEYS}
        if not all(map(math.isfinite, metrics[arm].values())):
            raise ValueError(f'Nonfinite metric at {path}')
        if arm == 'off':
            rate = dict(opportunities='',drops=0,actual=0.,expected=0.)
        else:
            _,cycles,stats = read_arm(path,n_test)
            tail_hashes.add(cycles[-1]['schedule_sha256'])
            if arm == 'F' and (stats['repeated_drop'] or stats['contributing_missed']):
                raise ValueError('F coverage invariant failed')
            rate = budget(path/'coverage.csv')
        rows.append(dict(scene=scene,seed=seed,arm=arm,**metrics[arm],**rate))
    if len(tail_hashes) != 1:
        raise ValueError('Actual tail schedule differs')
    pairs = [('A','off'),('F','off'),('F','A')]
    if 'A_repeat' in arms:
        pairs.append(('A_repeat','A'))
    for a,b in pairs:
        diffs.append(dict(scene=scene,seed=seed,comparison=f'{a}-{b}',
                          **{k:metrics[a][k]-metrics[b][k] for k in KEYS}))
    write_csv(folder/'paired_deltas.csv',diffs)
    fork.unlink(missing_ok=True)
    return rows,diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','run'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit()
        if args.mode == 'audit':
            return
        import torch
        if not torch.cuda.is_available():
            sys.exit('CUDA unavailable')
        rows, diffs, summary = [], [], []
        for scene in ('bonsai','garden'):
            for seed in (3,1,2):
                values, deltas = experiment(scene,seed)
                rows.extend(values)
                diffs.extend(deltas)
                write_csv(OUT/'metrics.csv',rows)
                write_csv(OUT/'paired_deltas.csv',diffs)
            for comparison in ('A-off','F-off','F-A'):
                group = [d for d in diffs if d['scene']==scene and d['comparison']==comparison]
                for k in KEYS:
                    v = [d[k] for d in group]
                    summary.append(dict(scene=scene,comparison=comparison,metric=k,seeds=len(v),
                                        mean=mean(v),sample_sd=stdev(v)))
        write_csv(OUT/'summary.csv',summary)


if __name__ == '__main__':
    main()
