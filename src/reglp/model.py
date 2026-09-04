"""ROMBasisNet: the time- and parameter-dependent basis network Psi_theta(x, t, mu)
from Section 3.1 of the paper.

The network is evaluated with Gauss-Legendre quadrature within each FV cell so
that its output approximates the *cell average* of the continuous basis
function, matching the FOM's finite-volume degrees of freedom (Eq. 8-9 in the
paper). The output is then rescaled so that each column has unit weighted
L2 norm before being handed to the projection / orthonormality losses.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ROMBasisNet(nn.Module):
    def __init__(
        self,
        K: int = 5,
        num_params: int = 2,
        depth_basis: int = 4,
        width_basis: int = 50,
        act_func1: nn.Module = nn.Tanh(),
        act_func2: nn.Module = nn.Identity(),
    ):
        super().__init__()
        self.K = K
        self.num_params = num_params

        layers = [nn.Linear(1 + 1 + num_params, width_basis), act_func1]
        for _ in range(depth_basis - 1):
            layers += [nn.Linear(width_basis, width_basis), act_func1]
        layers += [nn.Linear(width_basis, K), act_func2]

        self.net = nn.Sequential(*layers)

    def _gauss_quadrature(self, n_quad: int, device):
        z, w = np.polynomial.legendre.leggauss(n_quad)  # nodes/weights on [-1, 1]
        offsets = torch.tensor(z / 2.0, dtype=torch.float32, device=device)  # scaled to [-1/2, 1/2]
        weights = torch.tensor(w / 2.0, dtype=torch.float32, device=device)
        return offsets, weights

    def forward(self, x, t, mu, n_quad: int = 3):
        """
        Args:
            x:  [B, Nx, 1] cell-center coordinates
            t:  [B, 1] time
            mu: [B, P] parameters
            n_quad: number of Gauss-Legendre quadrature points per cell

        Returns:
            Psi: [B, Nx, K], weighted-L2-normalized basis matrix
        """
        B, Nx, _ = x.shape
        device = x.device

        if Nx > 1:
            dx_local = (x[:, 1, 0] - x[:, 0, 0]).view(B, 1, 1, 1)
            dx_vector = dx_local.view(B, 1, 1)
        else:
            dx_local = torch.ones(B, 1, 1, 1, device=device) * 1e-3
            dx_vector = torch.tensor(1e-3, device=device)

        quad_offsets, quad_weights = self._gauss_quadrature(n_quad, device)

        x_expanded = x.unsqueeze(2)  # [B, Nx, 1, 1]
        offsets_scaled = quad_offsets.view(1, 1, -1, 1) * dx_local
        x_quad = x_expanded + offsets_scaled  # [B, Nx, n_quad, 1]

        t_rep = t.view(B, 1, 1, 1).expand(B, Nx, n_quad, 1)
        mu_rep = mu.view(B, 1, 1, -1).expand(B, Nx, n_quad, self.num_params)

        net_input = torch.cat([x_quad, t_rep, mu_rep], dim=-1)
        flat_input = net_input.view(-1, net_input.shape[-1])

        continuous_psi = self.net(flat_input).view(B, Nx, n_quad, self.K)

        # Integrate over each cell to get the cell-average basis value.
        w_expanded = quad_weights.view(1, 1, -1, 1)
        Psi = torch.sum(continuous_psi * w_expanded, dim=2)  # [B, Nx, K]

        # Normalize each column to unit weighted L2 norm: sum(Psi_i^2 * dx) = 1
        weighted_sq_norm = torch.sum(Psi ** 2 * dx_vector, dim=1, keepdim=True)
        weighted_norm = torch.sqrt(weighted_sq_norm + 1e-12)

        return Psi / weighted_norm
