"""Dataset utilities for training the Reg-LP basis network on FOM snapshots."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SnapshotDataset(Dataset):
    """Flattens a list of simulation runs into individual (x, t, mu, u) snapshots.

    Each element of ``simulation_data`` must be a dict with:
        'U': np.array [Nx, Nt]        -- FOM snapshots
        'x': np.array [Nx]            -- spatial grid (cell centers)
        'tg': np.array [Nt]           -- time grid
        'param_vector': array-like [P] -- PDE parameters mu
    """

    def __init__(self, simulation_data: list[dict]):
        self.samples = []

        for sim in simulation_data:
            U, x, tg, mu = sim["U"], sim["x"], sim["tg"], sim["param_vector"]
            if isinstance(mu, list):
                mu = np.array(mu)

            Nx, Nt = U.shape
            dx = x[1] - x[0] if len(x) > 1 else 1.0

            x_tensor = torch.tensor(x, dtype=torch.float32)
            mu_tensor = torch.tensor(mu, dtype=torch.float32)
            dx_tensor = torch.tensor(dx, dtype=torch.float32)

            for j in range(Nt):
                self.samples.append(
                    {
                        "x": x_tensor,
                        "t": torch.tensor([tg[j]], dtype=torch.float32),
                        "mu": mu_tensor,
                        "u": torch.tensor(U[:, j], dtype=torch.float32),
                        "dx": dx_tensor,
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def snapshot_collate(batch):
    """Collate a list of samples into batched tensors for ROMBasisNet.

    Returns x:[B,Nx,1], t:[B,1], mu:[B,P], u:[B,Nx], dx:[B,1]
    """
    x = torch.stack([b["x"] for b in batch], dim=0).unsqueeze(-1)
    t = torch.stack([b["t"] for b in batch], dim=0)
    mu = torch.stack([b["mu"] for b in batch], dim=0)
    u = torch.stack([b["u"] for b in batch], dim=0)
    dx = torch.stack([b["dx"] for b in batch], dim=0).unsqueeze(-1)
    return x, t, mu, u, dx


def sample_and_concatenate(arrays: list[np.ndarray], sample_ratio: float = 0.2, random_state=None) -> np.ndarray:
    """Randomly subsample a fraction of columns from each 2D array and concatenate
    them horizontally. Used to build a manageable snapshot matrix for the global
    POD baseline without loading every time step of every training trajectory.
    """
    if not arrays:
        raise ValueError("Input list cannot be empty")
    if not (0 <= sample_ratio <= 1):
        raise ValueError("sample_ratio must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    sampled_arrays = []
    n_rows = arrays[0].shape[0]

    for i, arr in enumerate(arrays):
        if arr.ndim != 2:
            raise ValueError(f"Array {i} must be 2D, got shape {arr.shape}")
        if arr.shape[0] != n_rows:
            raise ValueError(f"Array {i} has {arr.shape[0]} rows, expected {n_rows}")

        n_cols = arr.shape[1]
        if n_cols == 0:
            continue

        n_sample = max(1, min(int(np.round(sample_ratio * n_cols)), n_cols))
        selected_cols = rng.choice(n_cols, size=n_sample, replace=False)
        sampled_arrays.append(arr[:, selected_cols])

    if not sampled_arrays:
        return np.empty((n_rows, 0))
    return np.concatenate(sampled_arrays, axis=1)
