"""Helpers to evaluate a trained ROMBasisNet on a spatial grid and to
weighted-QR-orthonormalize a basis matrix (used online per Section 3.3 so that
Psi^T W Psi = I exactly, at machine precision, without changing span(Psi)).
"""
from __future__ import annotations

import numpy as np
import torch


def get_basis_matrix(model, xs: np.ndarray, t: float, mu: np.ndarray, n_quad: int = 3) -> np.ndarray:
    """Evaluates Psi(t, mu) at grid points ``xs``. Returns [Nx, K] numpy array."""
    device = next(model.parameters()).device
    model.eval()

    x_tensor = torch.tensor(xs, dtype=torch.float32, device=device).view(1, -1, 1)
    t_tensor = torch.tensor([t], dtype=torch.float32, device=device).view(1, 1)
    mu_tensor = torch.tensor(mu, dtype=torch.float32, device=device).view(1, -1)

    with torch.no_grad():
        Psi_tensor = model(x_tensor, t_tensor, mu_tensor, n_quad=n_quad)

    return Psi_tensor.squeeze(0).cpu().numpy()


def compute_weighted_qr(Psi_raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted QR: returns Psi_ortho with Psi_ortho^T diag(weights) Psi_ortho = I,
    i.e. an exactly orthonormal basis (up to floating point) spanning the same
    column space as Psi_raw.
    """
    sqrt_w = np.sqrt(weights)[:, None]
    A = Psi_raw * sqrt_w
    Q_euc, _ = np.linalg.qr(A, mode="reduced")
    return Q_euc / sqrt_w
