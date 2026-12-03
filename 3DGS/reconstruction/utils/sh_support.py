"""Regularize second-order RGB SH components weakly constrained by training directions."""
import torch
from torch.nn.functional import normalize
from utils.sh_utils import C2


@torch.no_grad()
def design(points, centers):
    x, y, z = normalize(points[:, None] - centers[None], dim=-1).unbind(-1)
    return torch.stack((C2[0]*x*y, C2[1]*y*z, C2[2]*(2*z*z-x*x-y*y),
                        C2[3]*x*z, C2[4]*(x*x-y*y)), dim=-1)


def weak_band_loss(points, centers, coefficients):
    basis = design(points, centers)
    # Ridge-stabilized row-space fit, including for coincident directions.
    with torch.no_grad():
        gram = basis @ basis.transpose(1, 2)
        gram.diagonal(dim1=1, dim2=2).add_(0.001)
        fit = torch.linalg.solve(gram, basis)
        projection = basis.transpose(1, 2) @ fit
    residual = coefficients - projection @ coefficients
    return residual.abs().mean()
