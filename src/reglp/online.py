"""Online ROM stage (Section 3.3): forward-Euler time stepping with a
Galerkin projection onto the (time-varying) trial subspace, Eq. (21).

`online_rom_reglp` is the method used to produce every Reg-LP figure/table in
the paper: at each step the network basis is re-evaluated and weighted-QR
orthonormalized, then the FOM explicit-advection / implicit-diffusion update
is projected onto it.

`online_rom_pod_g` is the classical (fixed, global) POD-Galerkin baseline used
for comparison.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.sparse import diags

from .basis import compute_weighted_qr, get_basis_matrix
from .fom import godunov_flux_burgers


def online_rom_reglp(
    model,
    u0_fun,
    ul_fun,
    ur_fun,
    dt: float,
    nu: float,
    T: float,
    param_vector,
    M: int,
    n_quad: int = 3,
):
    """Reg-LP online solver with weighted-QR re-orthonormalization at every step.

    Returns:
        U_rom: [M, Nt] reconstructed solution.
        Alpha_rom: [K, Nt] reduced coordinates.
        tgrid: [Nt] time stamps.
    """
    dx = 1.0 / M
    x = np.linspace(dx / 2, 1 - dx / 2, M)
    weights = np.full(M, dx)

    def get_ortho_basis(t_val):
        Psi_raw = get_basis_matrix(model, x, t_val, param_vector, n_quad)
        return compute_weighted_qr(Psi_raw, weights)

    t = 0.0
    u0 = u0_fun(x).astype(float)

    Psi_n = get_ortho_basis(t)
    alpha = Psi_n.T @ (u0 * weights)  # Psi orthonormal -> alpha = Psi^T W u0

    alphas, tgrid = [alpha.copy()], [t]

    while t < T - 1e-15:
        u_curr = Psi_n @ alpha

        dt_step = min(dt, T - t)
        t_next = t + dt_step

        Psi_next = get_ortho_basis(t_next)

        u_left_bc, u_right_bc = ul_fun(t), ur_fun(t)
        G_interior = godunov_flux_burgers(u_curr[:-1], u_curr[1:])
        G_left = godunov_flux_burgers(np.array([u_left_bc]), np.array([u_curr[0]]))[0]
        G_right = godunov_flux_burgers(np.array([u_curr[-1]]), np.array([u_right_bc]))[0]
        G_full = np.concatenate(([G_left], G_interior, [G_right]))

        f_advec_fom = -(G_full[1:] - G_full[:-1])
        u_explicit_fom = u_curr + (dt_step / dx) * f_advec_fom

        gamma = dt_step * nu / dx ** 2
        main_diag = (1 + 2 * gamma) * np.ones(M)
        main_diag[0] += gamma
        main_diag[-1] += gamma
        off_diag = -gamma * np.ones(M - 1)
        A_fom = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()

        u_explicit_fom[0] += 2 * gamma * u_left_bc
        u_explicit_fom[-1] += 2 * gamma * u_right_bc

        # Galerkin projection onto span(Psi_next): (Psi^T W A Psi) alpha = Psi^T W u_explicit
        A_Psi = A_fom @ Psi_next
        LHS_rom = Psi_next.T @ (A_Psi * weights[:, None])
        RHS_rom = Psi_next.T @ (u_explicit_fom * weights)
        alpha_next = solve(LHS_rom, RHS_rom)

        alpha, t, Psi_n = alpha_next, t_next, Psi_next
        alphas.append(alpha.copy())
        tgrid.append(t)

    Nt = len(tgrid)
    U_rom = np.zeros((M, Nt))
    Alpha_rom = np.array(alphas).T
    for i, t_val in enumerate(tgrid):
        Psi_t = get_ortho_basis(t_val)
        U_rom[:, i] = Psi_t @ Alpha_rom[:, i]

    return U_rom, Alpha_rom, np.array(tgrid)


def online_rom_pod_g(
    Phi: np.ndarray,
    u0_fun,
    ul_fun,
    ur_fun,
    dt: float,
    nu: float,
    T: float,
    M: int,
):
    """Classical fixed-basis POD-Galerkin baseline (same FOM update, projected
    onto a static global basis Phi computed offline via SVD of snapshots).
    """
    dx = 1.0 / M
    x = np.linspace(dx / 2, 1 - dx / 2, M)
    weights = np.full(M, dx)

    t = 0.0
    u0 = u0_fun(x).astype(float)

    Phi_w = Phi * weights[:, None]
    M_rom = Phi.T @ Phi_w
    alpha = solve(M_rom, Phi.T @ (u0 * weights))

    alphas, tgrid = [alpha.copy()], [t]

    while t < T - 1e-15:
        u_curr = Phi @ alpha
        dt_step = min(dt, T - t)
        t_next = t + dt_step

        u_left_bc, u_right_bc = ul_fun(t), ur_fun(t)
        G_interior = godunov_flux_burgers(u_curr[:-1], u_curr[1:])
        G_left = godunov_flux_burgers(np.array([u_left_bc]), np.array([u_curr[0]]))[0]
        G_right = godunov_flux_burgers(np.array([u_curr[-1]]), np.array([u_right_bc]))[0]
        G_full = np.concatenate(([G_left], G_interior, [G_right]))

        f_advec_fom = -(G_full[1:] - G_full[:-1])
        u_explicit_fom = u_curr + (dt_step / dx) * f_advec_fom

        gamma = dt_step * nu / dx ** 2
        main_diag = (1 + 2 * gamma) * np.ones(M)
        main_diag[0] += gamma
        main_diag[-1] += gamma
        off_diag = -gamma * np.ones(M - 1)
        A_fom = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).toarray()

        u_explicit_fom[0] += 2 * gamma * u_left_bc
        u_explicit_fom[-1] += 2 * gamma * u_right_bc

        A_Psi = A_fom @ Phi
        LHS_rom = Phi_w.T @ A_Psi
        RHS_rom = Phi_w.T @ u_explicit_fom
        alpha = solve(LHS_rom, RHS_rom)

        t = t_next
        alphas.append(alpha.copy())
        tgrid.append(t)

    Alpha_rom = np.array(alphas).T
    U_rom = Phi @ Alpha_rom
    return U_rom, Alpha_rom, np.array(tgrid)
