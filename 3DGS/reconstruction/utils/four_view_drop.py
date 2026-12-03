"""Paired four-camera dropout experiment. All windows start at an empty camera pool."""
import csv
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch


def camera_names(scene):
    return [v.image_name for v in scene.getTrainCameras()]


def save_fork(path, model, step, scene):
    state = dict(model=model.capture(), step=step, cameras=camera_names(scene),
                 python=random.getstate(), numpy=np.random.get_state(),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    torch.save(state, str(path) + '.tmp')
    os.replace(str(path) + '.tmp', path)


def restore_fork(path, model, opt, scene, expected_step=None):
    state = torch.load(path, weights_only=False)
    if state['cameras'] != camera_names(scene) or state['step'] != (opt.densify_until_iter if expected_step is None else expected_step):
        raise ValueError('Fork camera order or densification boundary changed')
    model.restore(state['model'], opt)
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    return state['step']


class CycleMasks:
    def __init__(self, arm, device, seed=20261203):
        self.arm = arm
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.uniform = None
        self.offset = 0.

    def multiplier(self, points, slot, p):
        if slot == 0:
            self.offset = 0.
        if slot == 0 or self.arm == 'A':
            self.uniform = torch.rand(len(points), device=points.device, generator=self.generator)
        lower = self.offset if self.arm in ('F','G') else 0.
        upper = lower + p
        if self.arm != "G" and upper > 1:
            raise ValueError('Four-view exclusion requires the sum of probabilities <= 1')
        dropped = (self.uniform >= lower) & (self.uniform < upper)
        self.offset = upper
        return (~dropped).float() / (1-p)


def contributing(render, camera, model, pipe, bg):
    # Derivative of the red-channel sum w.r.t. red color is the sum of
    # alpha-compositing weights across pixels, including occlusion.
    colors = torch.zeros_like(model.get_xyz, requires_grad=True)
    image = render(camera, model, pipe, bg, override_color=colors)['render']
    weights, = torch.autograd.grad(image[0].sum(), colors)
    return weights[:, 0].detach()


class Coverage:
    def __init__(self, directory, weighted=False):
        self.path = Path(directory) / 'coverage.csv'
        self.groups = ContributionGroups(self.path.with_name('groups.csv')) if weighted else None
        self.digest = hashlib.sha256()

    def observe(self, step, slot, camera, bg, visible, contribution, kept):
        if slot == 0:
            self.names, self.backgrounds, self.counts = [], [], {}
            self.view_drops = []
            self.drops = torch.zeros_like(kept, dtype=torch.uint8)
        self.names.append(camera)
        self.backgrounds.append(bg.detach())
        self.drops += ~kept
        if self.groups is not None:
            self.view_drops.append((~kept).sum())
        if contribution is not None:
            if self.groups is not None:
                self.groups.add(step, slot, contribution, kept)
            contribution = contribution > 1e-6
        for label, mask in [('projected', visible), ('contributing', contribution)]:
            if mask is None:
                continue
            if slot == 0:
                self.counts[label] = [torch.zeros_like(self.drops), torch.zeros_like(self.drops)]
            seen, survived = self.counts[label]
            seen += mask
            survived += mask & kept
        if slot != 3:
            return
        if len(set(self.names)) != 4:
            raise RuntimeError('A four-view cycle repeated a camera')
        self.digest.update(repr(self.names).encode())
        self.digest.update(torch.stack(self.backgrounds).cpu().numpy().tobytes())
        row = dict(step=step, points=kept.numel(), repeated_drop=int((self.drops >= 2).sum()),
                   total_drops=int(self.drops.sum()), schedule_sha256=self.digest.hexdigest())
        if self.groups is not None:
            for i, name in enumerate(self.names):
                row[f'camera_{i}'] = name
                row[f'drops_{i}'] = int(self.view_drops[i])
        for label in ('projected', 'contributing'):
            row[label+'_multi'] = row[label+'_missed'] = ''
            if label in self.counts:
                seen, survived = self.counts[label]
                row[label+'_multi'] = int((seen >= 2).sum())
                row[label+'_missed'] = int(((seen >= 2) & (survived == 0)).sum())
        first = not self.path.exists()
        with self.path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if first:
                writer.writeheader()
            writer.writerow(row)


class ContributionGroups:
    """Per-probe sums of clean-render alpha-compositing mass; one sample = Gaussian x cycle."""
    def __init__(self, path):
        self.path = Path(path)

    def add(self, step, slot, weight, kept):
        if slot == 0:
            self.total = torch.zeros_like(weight, dtype=torch.float64)
            self.removed = torch.zeros_like(self.total)
            self.seen = torch.zeros_like(kept, dtype=torch.uint8)
            self.survived = torch.zeros_like(self.seen)
        if not torch.isfinite(weight).all():
            raise ValueError("Nonfinite clean-render weight")
        active = weight > 1e-6
        mass = torch.where(active, weight, 0.)
        self.total += mass
        self.removed += mass * (~kept)
        self.seen += active
        self.survived += active & kept
        if slot != 3:
            return
        if not torch.isfinite(weight).all() or not torch.isfinite(self.total).all():
            raise ValueError('Invalid contribution probe')
        ids = torch.where(self.seen > 0)[0]
        # Rank across all contributing Gaussians within this arm and cycle.
        high = torch.zeros_like(kept)
        order = torch.argsort(self.total[ids], descending=True, stable=True)
        high[ids[order[:(len(ids)+9)//10]]] = True
        rows = []
        for k in range(1, 5):
            group = self.seen == k
            missed = group & (self.survived == 0)
            rows.append(dict(step=step, k=k, samples=int(group.sum()), missed=int(missed.sum()),
                             mass=float(self.total[group].sum()),
                             dropped_mass=float(self.removed[group].sum()),
                             missed_mass=float(self.total[missed].sum()),
                             high_samples=int((group & high).sum()),
                             high_missed=int((missed & high).sum()),
                             high_missed_mass=float(self.total[missed & high].sum())))
        header = not self.path.exists()
        with self.path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if header:
                writer.writeheader()
            writer.writerows(rows)
