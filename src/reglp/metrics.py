"""Error metrics and diagnostics used in the paper's numerical section (4.3-4.6):
relative L2 errors, projection-only errors (both learned and fixed bases),
basis rank / conditioning, and total variation.
"""
from __future__ import annotations

import numpy as np

from .basis import get_basis_matrix


def _cell_weights(x: np.ndarray) -> np.ndarray:
    if len(x) > 1:
        dx = np.diff(x)
        return np.append(dx, dx[-1])
    return np.array([1.0])


def compute_relative_error(U_fom: np.ndarray, U_approx: np.ndarray, x: np.ndarray) -> dict:
    """Relative weighted-L2 error between two sets of snapshots, per Eq. (29)."""
    weights = _cell_weights(x)
    diff = U_fom - U_approx

    numerator = np.sqrt(np.sum((diff ** 2) * weights[:, None], axis=0))
    denominator = np.sqrt(np.sum((U_fom ** 2) * weights[:, None], axis=0))

    mask = denominator > 1e-12
    errors_time = np.zeros(U_fom.shape[1])
    errors_time[mask] = numerator[mask] / denominator[mask]

    return {
        "errors_time": errors_time,
        "avg_rel_error": float(np.mean(errors_time)),
        "abs_err": numerator,
    }


def compute_projection_analysis(data_dict: dict, model, n_quad: int = 3) -> dict:
    """Projects FOM snapshots onto the *learned* time/parameter-dependent basis
    (best-approximation error, Eq. 30) and reports basis orthogonality deviation.
    """
    U_fom, x, tg, mu = data_dict["U"], data_dict["x"], data_dict["tg"], data_dict["param_vector"]
    Nx, Nt = U_fom.shape
    weights = _cell_weights(x)

    U_proj = np.zeros_like(U_fom)
    errors, rel_errors, orth_errors = [], [], []

    for i in range(Nt):
        u_snapshot = U_fom[:, i]
        Psi = get_basis_matrix(model, x, tg[i], mu, n_quad=n_quad)

        Psi_w = Psi * weights[:, None]
        G = Psi.T @ Psi_w
        b = Psi.T @ (u_snapshot * weights)

        orth_errors.append(np.linalg.norm(G - np.eye(G.shape[0]), "fro"))
        alpha = np.linalg.solve(G, b)

        u_recon = Psi @ alpha
        U_proj[:, i] = u_recon

        diff = u_snapshot - u_recon
        numerator = np.sqrt(np.sum((diff ** 2) * weights))
        denominator = np.sqrt(np.sum((u_snapshot ** 2) * weights))
        errors.append(numerator)
        rel_errors.append(0.0 if denominator < 1e-12 else numerator / denominator)

    return {
        "U_proj": U_proj,
        "errors_time": np.array(errors),
        "relerrors_time": np.array(rel_errors),
        "avg_rel_error": float(np.mean(rel_errors)),
        "basis_orthogonality_error": float(np.mean(orth_errors)),
    }


def compute_fixed_projection_error(data_dict: dict, Phi: np.ndarray) -> dict:
    """Projects FOM snapshots onto a fixed global basis (e.g. global POD), Eq. (30)
    specialized to a time-independent Phi.
    """
    U_fom, x = data_dict["U"], data_dict["x"]
    weights = _cell_weights(x)

    Phi_w = Phi * weights[:, None]
    M_rom = Phi.T @ Phi_w
    B_rom = Phi.T @ (U_fom * weights[:, None])
    Alpha = np.linalg.solve(M_rom, B_rom)
    U_proj = Phi @ Alpha

    diff = U_fom - U_proj
    numerator = np.sqrt(np.sum((diff ** 2) * weights[:, None], axis=0))
    denominator = np.sqrt(np.sum((U_fom ** 2) * weights[:, None], axis=0))
    denominator[denominator < 1e-12] = 1.0
    errors_time = numerator / denominator

    return {"U_proj": U_proj, "errors_time": errors_time, "avg_rel_error": float(np.mean(errors_time))}


def analyze_basis_quality(model, x: np.ndarray, tg: np.ndarray, param_vector, n_quad: int = 3) -> dict:
    """Numerical rank and Gram-matrix condition number of Psi(t, mu) over a time
    trajectory (Section 4.4 diagnostics)."""
    weights = _cell_weights(x)
    ranks, conds = [], []

    for t_val in tg:
        Psi = get_basis_matrix(model, x, t_val, param_vector, n_quad=n_quad)
        Psi_w = Psi * weights[:, None]
        G = Psi.T @ Psi_w

        ranks.append(np.linalg.matrix_rank(Psi))
        eigvals = np.linalg.eigvalsh(G)
        eigvals = eigvals[eigvals > 1e-14]
        conds.append(eigvals.max() / eigvals.min() if len(eigvals) else np.nan)

    ranks, conds = np.array(ranks), np.array(conds)
    return {
        "avg_rank": float(np.mean(ranks)),
        "min_rank": int(np.min(ranks)),
        "avg_cond_number": float(np.mean(conds)),
        "ranks_time": ranks,
        "cond_numbers_time": conds,
    }


def compute_tvd_evolution(u: np.ndarray) -> np.ndarray:
    """Discrete total variation TV(u^n) = sum_i |u_{i+1} - u_i| at each time step.
    ``u`` has shape [Nx, Nt].
    """
    return np.sum(np.abs(np.diff(u, axis=0)), axis=0)


def compute_quadratic_entropy(u: np.ndarray, dx: float) -> np.ndarray:
    """Discrete quadratic entropy E(u) = 0.5 * u^T M u = (dx/2) * ||u||_2^2 (Eq. 31)."""
    return 0.5 * dx * np.sum(u ** 2, axis=0)


def compute_grid_errors(u: np.ndarray, u_ref: np.ndarray, relative: bool = True, eps: float = 1e-14):
    """Compares a coarse-grid solution ``u`` against a finer-grid reference
    ``u_ref`` (which must live on an integer-multiple grid), returning L1, L2,
    Linf errors.
    """
    M, N = len(u) - 1, len(u_ref) - 1
    if N % M:
        raise ValueError("Fine grid must be an integer multiple of coarse grid.")
    k = N // M

    u_ref_on_coarse = u_ref[::k]
    err = u - u_ref_on_coarse
    dx = 1.0 / M

    L1 = np.sum(np.abs(err)) * dx
    L2 = np.sqrt(np.sum(err ** 2) * dx)
    Linf = np.max(np.abs(err))

    if relative:
        L1 /= max(np.sum(np.abs(u_ref_on_coarse)) * dx, eps)
        L2 /= max(np.sqrt(np.sum(u_ref_on_coarse ** 2) * dx), eps)
        Linf /= max(np.max(np.abs(u_ref_on_coarse)), eps)

    return L1, L2, Linf
