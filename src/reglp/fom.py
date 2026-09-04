"""Full-order model: finite-volume Godunov discretization of the (viscous) Burgers
equation, solved with an explicit advection / implicit diffusion (IMEX) scheme.

Setting nu = 0 recovers the inviscid Burgers benchmark used throughout the paper;
the FV grid and Godunov flux still act as a well-defined FOM.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def flux_burgers(u: np.ndarray) -> np.ndarray:
    """Physical flux for Burgers' equation: f(u) = 0.5 * u^2."""
    return 0.5 * u ** 2


def godunov_flux_burgers(uL: np.ndarray, uR: np.ndarray) -> np.ndarray:
    """Exact Godunov numerical flux for the (convex) Burgers flux.

    - Shock branch (uL > uR): flux = max(f(uL), f(uR))
    - Rarefaction branch (uL <= uR): flux = min(f(uL), f(uR)), or 0 if the
      sonic point u=0 lies inside the fan.
    """
    fL = flux_burgers(uL)
    fR = flux_burgers(uR)
    G = np.empty_like(uL)

    mask_S = uL > uR
    if np.any(mask_S):
        G[mask_S] = np.maximum(fL[mask_S], fR[mask_S])

    mask_R = ~mask_S
    if np.any(mask_R):
        uLr, uRr = uL[mask_R], uR[mask_R]
        sonic_cross = (uLr < 0) & (uRr > 0)
        g_rare = np.minimum(flux_burgers(uLr), flux_burgers(uRr))
        G[mask_R] = np.where(sonic_cross, 0.0, g_rare)

    return G


def create_u0(x1: float, x2: float, u1_val: float, u2_val: float):
    """Piecewise-constant initial condition: u1_val on [x1, x2], u2_val elsewhere."""

    def u0(x):
        return np.where((x1 <= x) & (x <= x2), u1_val, u2_val)

    return u0


def solve_fom(
    M: int,
    u0_fun,
    ul_fun,
    ur_fun,
    dt: float | None,
    nu: float,
    T: float,
    CFL: float = 0.5,
):
    """IMEX finite-volume solver for the viscous Burgers equation on Omega=(0,1).

    Explicit Godunov advection + implicit (tridiagonal) diffusion.

    Args:
        M: number of finite-volume cells.
        u0_fun: callable, initial condition u0(x).
        ul_fun, ur_fun: callables of time, Dirichlet boundary values u(0,t), u(1,t).
        dt: fixed time step; if None, an adaptive step dt = CFL * dx / max|u| is
            used instead (matching the dataset-generation FOM in the paper).
        nu: viscosity coefficient (nu=0 -> inviscid Burgers).
        T: final time.
        CFL: CFL number used only when dt is None.

    Returns:
        U: solution snapshots, shape [M, Nt].
        x: cell-center grid, shape [M].
        F: stored advective flux differences per step, shape [M, Nt-1].
        tgrid: list of time instances, length Nt.
    """
    dx = 1.0 / M
    x = np.linspace(dx / 2, 1 - dx / 2, M)
    u = u0_fun(x).astype(float)

    snaps, advec_snaps, tgrid = [u.copy()], [], [0.0]
    t = 0.0

    while t < T - 1e-15:
        if dt is None:
            max_speed = np.max(np.abs(u)) + 1e-8
            dt_step = CFL * dx / max_speed
        else:
            dt_step = dt
        dt_step = min(dt_step, T - t)
        t_next = t + dt_step

        u_left_bc = ul_fun(t)
        u_right_bc = ur_fun(t)

        G_interior = godunov_flux_burgers(u[:-1], u[1:])
        G_left = godunov_flux_burgers(np.array([u_left_bc]), np.array([u[0]]))[0]
        G_right = godunov_flux_burgers(np.array([u[-1]]), np.array([u_right_bc]))[0]
        G_full = np.concatenate(([G_left], G_interior, [G_right]))

        advec_update = -(G_full[1:] - G_full[:-1])

        gamma = dt_step * nu / dx ** 2
        ab = np.zeros((3, M))
        ab[0, 1:] = -gamma
        ab[1, :] = 1 + 2 * gamma
        ab[2, :-1] = -gamma
        ab[1, 0] = 1 + 3 * gamma
        ab[1, -1] = 1 + 3 * gamma

        rhs = u + (dt_step / dx) * advec_update
        rhs[0] += 2 * gamma * u_left_bc
        rhs[-1] += 2 * gamma * u_right_bc

        # With nu=0, gamma=0 and this banded solve reduces to the identity,
        # i.e. a purely explicit Godunov update -- kept unconditional to match
        # the viscous case exactly.
        u = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True)

        t = t_next
        snaps.append(u.copy())
        advec_snaps.append(advec_update.copy())
        tgrid.append(t)

    U = np.column_stack(snaps)
    F = np.column_stack(advec_snaps)
    return U, x, F, tgrid
