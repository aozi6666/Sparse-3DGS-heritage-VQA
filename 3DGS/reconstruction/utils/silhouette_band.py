"""Alpha supervision within two pixels of a training silhouette."""
import torch.nn.functional as F


def band_loss(alpha, mask):
    target = (mask.detach().reshape(1, 1, *mask.shape[-2:]) > 0.5).to(alpha)
    outer = F.max_pool2d(target, 5, 1, 2) - target
    inner = F.max_pool2d(1 - target, 5, 1, 2) - (1 - target)
    error = (alpha.reshape_as(target) - target).abs()
    return 0.5 * ((outer * error).sum() / outer.sum().clamp_min(1)
                  + (inner * error).sum() / inner.sum().clamp_min(1))
