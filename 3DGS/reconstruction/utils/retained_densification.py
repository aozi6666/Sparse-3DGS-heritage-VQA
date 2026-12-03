"""Compare projected and retained observations at actual densification events."""
import csv
from pathlib import Path

import torch


def ranked(scores, eligible, count):
    ids = torch.where(eligible)[0]
    order = torch.argsort(scores[ids], descending=True, stable=True)
    mask = torch.zeros_like(eligible)
    mask[ids[order[:count]]] = True
    return mask


class ObservationAudit:
    def __init__(self, reference, directory, mode, budget=None):
        self.directory = Path(directory)
        self.mode = mode
        self.budget = budget
        self.reset(reference)

    def reset(self, reference):
        self.count = torch.zeros_like(reference[:, 0])
        self.total = torch.zeros_like(self.count)
        self.dropped_nonzero = torch.zeros_like(self.count)
        self.dropped_sum = torch.zeros_like(self.count)

    def prune(self, keep):
        self.count = self.count[keep]
        self.total = self.total[keep]
        self.dropped_nonzero = self.dropped_nonzero[keep]
        self.dropped_sum = self.dropped_sum[keep]

    def observe(self, xy_grad, visible, keep):
        retained = visible & keep
        grad = xy_grad[:, :2].norm(dim=-1)
        self.count[retained] += 1
        self.total[retained] += grad[retained]
        dropped = visible & ~keep
        self.dropped_nonzero += dropped & (grad > 0)
        self.dropped_sum[dropped] += grad[dropped]

    def decide(self, step, grad_sum, observations, small, threshold):
        n = observations.flatten()
        old = grad_sum.flatten() / n.clamp_min(1)
        new = self.total / self.count.clamp_min(1)
        a = (n > 0) & (old >= threshold)
        b = (self.count > 0) & (new >= threshold)
        extra = b & ~a
        size = int(b.sum())
        ranked_old = ranked(old, n > 0, size)
        common = int((ranked_old & b).sum())
        chosen = b if self.mode == 'retained' else a
        if self.mode in ('matched', 'rerank'):
            row = self.budget[step]
            scores, eligible = (new, self.count > 0) if self.mode == 'rerank' else (old, n > 0)
            chosen = ranked(scores, eligible & small, int(row['clones']))
            chosen |= ranked(scores, eligible & ~small, int(row['splits']))
        row = dict(step=step, threshold=threshold, points=n.numel(),
                   projected=int(n.sum()), retained=int(self.count.sum()),
                   dropped_nonzero=int(self.dropped_nonzero.sum()),
                   dropped_gradient_sum=float(self.dropped_sum.double().sum()),
                   original_candidates=int(a.sum()), retained_candidates=size,
                   shared=int((a & b).sum()), retained_only=int(extra.sum()),
                   retained_only_obs_sum=int(self.count[extra].sum()),
                   retained_only_single=int((extra & (self.count == 1)).sum()),
                   equal_budget_swaps=size-common,
                   clones=int((chosen & small).sum()), splits=int((chosen & ~small).sum()))
        if self.mode in ('matched', 'rerank'):
            row.update(target_clones=int(self.budget[step]['clones']),
                       target_splits=int(self.budget[step]['splits']))
        path = self.directory/'windows.csv'
        header = not path.exists()
        with path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if header:
                writer.writeheader()
            writer.writerow(row)
        if self.mode == 'audit':
            return None
        # Feed the existing >= threshold selector, preserving clone/split/prune logic.
        return chosen[:, None].to(grad_sum.dtype) * threshold
