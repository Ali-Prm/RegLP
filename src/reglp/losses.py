"""Loss functions from Section 3.2: the projection loss L_proj (Eq. 15) and the
orthonormality regularizer L_orth (Eq. 17).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def loss_projection_lstsq(Phi, u, dx=None, w=None):
    """L_proj: weighted best-approximation (least-squares) error of projecting
    the FOM snapshot ``u`` onto the learned local subspace span(Phi).

    Solved stably via a weighted QR rather than forming the normal equations.

    Args:
        Phi: [B, Nx, K] basis matrix.
        u:   [B, Nx] FOM snapshot.
        dx:  [B, 1] or scalar cell width (uniform grid), used if w is None.
        w:   [B, Nx] optional per-node mass-matrix weights.
    """
    B, Nx, r = Phi.shape
    device = Phi.device

    if w is not None:
        sqrt_M = torch.sqrt(w).view(B, Nx, 1)
    else:
        if dx is None:
            dx = 1.0 / Nx
        if not torch.is_tensor(dx):
            dx = torch.tensor(dx, device=device)
        sqrt_M = torch.sqrt(dx.view(B, 1, 1))

    A = Phi * sqrt_M
    y = u.view(B, Nx, 1) * sqrt_M

    Q, _ = torch.linalg.qr(A, mode="reduced")
    Qt_y = torch.bmm(Q.transpose(1, 2), y)
    y_proj = torch.bmm(Q, Qt_y)
    residual = y - y_proj

    return (residual * residual).sum(dim=1).mean().float()


def loss_orthonormality(Phi, dx=None, w=None):
    """L_orth: ||Phi^T M Phi - I||_F^2, penalizing deviation of the discrete
    Gram matrix from the identity (Eq. 17).
    """
    B, Nx, r = Phi.shape
    device = Phi.device

    if w is not None:
        M_weights = w.view(B, Nx, 1)
    else:
        if dx is None:
            dx = 1.0 / Nx
        if not torch.is_tensor(dx):
            dx = torch.tensor(dx, device=device)
        M_weights = dx.view(B, 1, 1)

    Phi_weighted = Phi * M_weights
    G = torch.bmm(Phi.transpose(1, 2), Phi_weighted)
    I = torch.eye(r, device=device).unsqueeze(0).expand(B, r, r)

    return F.mse_loss(G, I, reduction="sum") / B
