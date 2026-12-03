"""Compensate center optical thickness on retained Gaussian primitives."""
import torch


def compensate(opacity, multiplier):
    bounded = opacity.clamp_max(1 - torch.finfo(opacity.dtype).eps)
    return -torch.expm1(torch.log1p(-bounded) * multiplier[:, None])
