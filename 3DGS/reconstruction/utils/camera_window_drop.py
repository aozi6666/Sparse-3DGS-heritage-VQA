"""Control the coupling of per-view masks without changing their Bernoulli marginals."""
import csv
import hashlib
import math
from pathlib import Path

import torch


class WindowMasks:
    def __init__(self, arm, n, device, seed):
        if arm not in ('A', 'F', 'shift') or (arm == 'shift' and n != 4):
            raise ValueError((arm,n))
        self.arm, self.n = arm,n
        self.shift = 2 if arm == 'shift' else 0
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.phase = None

    def multiplier(self, points, slot, p):
        window_slot = (slot-self.shift) % self.n
        if self.phase is None or window_slot == 0 or self.arm == 'A':
            self.phase = torch.rand(len(points),device=points.device,generator=self.generator)
            self.offset = 0.
        # Allocate an interval of length p on a unit circle, wrapping past 1.
        lo = self.offset % 1.
        hi = lo+p
        drop = (self.phase >= lo) & (self.phase < hi)
        if hi > 1:
            drop |= self.phase < hi-1
        self.offset += p
        return (~drop).float()/(1-p)


class CameraRounds:
    def __init__(self, directory, n, arm, tail_steps):
        self.path = Path(directory)/'rounds.csv'
        self.digest = hashlib.sha256()
        self.n, self.arm, self.tail_steps = n,arm,tail_steps

    def observe(self, cycle, slot, camera, bg, visible, support, kept, p):
        if slot == 0:
            self.names, self.backgrounds, self.rates = [],[],[]
            self.drops = torch.zeros_like(kept,dtype=torch.uint8)
            self.seen = torch.zeros_like(self.drops)
            self.survived = torch.zeros_like(self.drops)
            self.mass = torch.zeros_like(kept,dtype=torch.float64)
            self.projected = torch.zeros_like(self.drops)
            self.projected_kept = torch.zeros_like(self.drops)
        self.names.append(camera)
        self.backgrounds.append(bg.detach())
        self.rates.append(p)
        self.drops += ~kept
        self.projected += visible
        self.projected_kept += visible & kept
        if support is not None:
            active = support > 1e-6
            self.seen += active
            self.survived += active & kept
            self.mass += torch.where(active,support,0.)
        if slot != self.n-1 and cycle*self.n+slot+1 != self.tail_steps:
            return
        if len(set(self.names)) != len(self.names):
            raise ValueError('Camera repeated within a real camera round')
        self.digest.update(repr(self.names).encode())
        self.digest.update(torch.stack(self.backgrounds).cpu().numpy().tobytes())
        bound = math.ceil(math.fsum(self.rates))
        complete = len(self.names)==self.n
        # For shift study exclude real rounds touching partial sampler windows in ALL arms.
        eligible = complete and (self.n!=4 or 0<cycle<self.tail_steps//4-1)
        row = dict(cycle=cycle, complete=int(complete),eligible=int(eligible),slots=len(self.names),
                   schedule=self.digest.hexdigest(), bound=bound, points=len(kept),
                   drops=int(self.drops.sum()),repeated=int((self.drops>=2).sum()),
                   above_bound=int((self.drops>bound).sum()),
                   projected=int((self.projected>bound).sum()),
                   projected_missed=int(((self.projected>bound)&(self.projected_kept==0)).sum()),
                   probe=int(support is not None))
        if self.arm=='F' and row['above_bound']:
            raise ValueError('Aligned arm exceeded real-round drop budget')
        for k in range(1,self.n+1):
            if support is None:
                for label in ('samples','missed','mass','missed_mass'):
                    row[f'{label}_{k}']=''
                continue
            group = self.seen==k
            missed = group & (self.survived==0)
            for label, value in [('samples',group.sum()),('missed',missed.sum()),
                                 ('mass',self.mass[group].sum()),('missed_mass',self.mass[missed].sum())]:
                row[f'{label}_{k}']=value.item() if support is not None else ''
        first = not self.path.exists()
        with self.path.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row)
            if first:
                w.writeheader()
            w.writerow(row)
