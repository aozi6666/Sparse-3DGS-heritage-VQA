"""Redistribute a fixed opacity-drop budget using detached Gaussian axis ratios."""
import torch


@torch.no_grad()
def probabilities(scales, p):
    axes = scales.detach().float().sort(dim=-1).values
    elongation = 1 - axes[:, 1] / axes[:, 2].clamp_min(1e-12)
    # Centering preserves the population mean p. Limit excursion at both endpoints.
    return p + 0.5 * min(p, 1-p) * (elongation.mean() - elongation)
