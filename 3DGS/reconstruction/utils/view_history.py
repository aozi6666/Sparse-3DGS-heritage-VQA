"""Next-cycle forecasts from completed clean-render probes, indexed by stable Gaussian and camera IDs."""
import csv
from pathlib import Path

import torch


class ViewHistory:
    def __init__(self, cameras, directory):
        self.cameras = {name:i for i,name in enumerate(sorted(cameras))}
        if len(self.cameras) != 4:
            raise ValueError("Expected four distinct training images")
        self.path = Path(directory)/'history_pairs.csv'
        self.previous = None
        self.previous_cycle = -2

    def probability(self, cycle, camera, base, points):
        if self.previous_cycle != cycle-1:
            return torch.full_like(points[:,0], base)
        prior, active = self.previous
        cam = self.cameras[camera]
        protect = prior == cam
        donors = (active.sum(1) >= 2) & active[:,cam]
        n, m = protect.sum(), donors.sum()
        # Cap all marginals at 1/4, making the four intervals disjoint even with shuffled cameras.
        transfer = torch.minimum(n * (base/2), m * max(0., .25-base))
        return base - protect.float()*(transfer/n.clamp_min(1)) + donors.float()*(transfer/m.clamp_min(1))

    def record(self, cycle, slot, camera, weight, step):
        if slot == 0:
            self.weights = {}
        if camera in self.weights or not torch.isfinite(weight).all():
            raise ValueError("Invalid probe")
        self.weights[camera] = torch.where(weight > 1e-6, weight, 0.)
        if slot != 3:
            return
        w = torch.stack([self.weights[name] for name in self.cameras],dim=1)
        del self.weights
        active = w > 0
        mass = w.double().sum(1)
        ids = torch.where(mass > 0)[0]
        high = torch.zeros_like(mass,dtype=torch.bool)
        high[ids[torch.argsort(mass[ids],descending=True,stable=True)[:(len(ids)+9)//10]]] = True
        dominant = w.argmax(1)
        single = active.sum(1)==1
        target = single & high
        predicted_camera = torch.where(target,dominant,-1)
        if cycle % 25 == 1:
            if self.previous_cycle != cycle-1:
                raise ValueError("Past and future probes must be adjacent")
            prior = self.previous[0]
            pred = prior >= 0
            same = pred & (prior == dominant)
            hit = same & target
            row = dict(step=step,predicted=int(pred.sum()),actual=int(target.sum()),
                       same_dominant=int((same & (mass>0)).sum()),same_sole=int((same & single).sum()),
                       exact=int(hit.sum()),actual_mass=float(mass[target].sum()),
                       exact_mass=float(mass[hit].sum()),total_mass=float(mass.sum()))
            header = not self.path.exists()
            with self.path.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=row)
                if header:
                    writer.writeheader()
                writer.writerow(row)
        self.previous = predicted_camera,active
        self.previous_cycle = cycle
