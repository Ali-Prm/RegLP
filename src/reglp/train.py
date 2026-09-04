"""Training loop for ROMBasisNet: minimizes J(theta) = L_proj + lambda_orth * L_orth
(Eq. 18), with an adaptive schedule for lambda_orth (small early so the
projection term dominates, then increased to enforce orthonormality).
"""
from __future__ import annotations

import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from .dataset import SnapshotDataset, snapshot_collate
from .losses import loss_orthonormality, loss_projection_lstsq


def piecewise_lambda_schedule(a: float, b: float, c: float, x1: int, x2: int):
    """Returns a function epoch -> lambda_orth taking value a for epoch < x1,
    b for x1 <= epoch <= x2, and c for epoch > x2. Matches the schedule used
    to train the models reported in the paper (e.g. 1e-6 -> 2e-6 -> 3e-6).
    """

    def f(epoch):
        if epoch < x1:
            return a
        elif epoch <= x2:
            return b
        return c

    return f


def train_rom_basis(
    model,
    simulation_data,
    epochs: int = 500,
    batch_size: int = 32,
    lr: float = 1e-3,
    lambda_func=None,
    n_quad_points: int = 3,
    val_fraction: float = 0.2,
    seed: int | None = None,
):
    """Trains a ROMBasisNet on FOM snapshots.

    Args:
        model: an untrained (or warm-started) ROMBasisNet.
        simulation_data: list of dicts, see `reglp.dataset.SnapshotDataset`.
        lambda_func: callable epoch -> lambda_orth. Defaults to a constant 1e-6.

    Returns:
        (model, history) where history holds per-epoch train/val loss curves.
    """
    if lambda_func is None:
        lambda_func = lambda epoch: 1e-6  # noqa: E731

    dataset = SnapshotDataset(simulation_data)
    val_size = int(val_fraction * len(dataset))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=snapshot_collate)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=snapshot_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-6)

    history = {k: [] for k in ["train_total", "val_total", "train_proj", "val_proj", "train_orth", "val_orth"]}

    print(f"Train snapshots: {len(train_dataset)} | Val snapshots: {len(val_dataset)} | Device: {device}")
    start_time = time.time()

    for epoch in range(epochs):
        current_lambda = lambda_func(epoch)

        model.train()
        t_loss = t_proj = t_orth = 0.0
        for batch in train_loader:
            x, t, mu, u, dx = (b.to(device) for b in batch)
            optimizer.zero_grad()

            Phi = model(x, t, mu, n_quad=n_quad_points)
            l_proj = loss_projection_lstsq(Phi, u, dx=dx)
            l_orth = loss_orthonormality(Phi, dx=dx)
            loss = l_proj + current_lambda * l_orth
            loss.backward()
            optimizer.step()

            bsz = x.size(0)
            t_loss += loss.item() * bsz
            t_proj += l_proj.item() * bsz
            t_orth += l_orth.item() * bsz

        train_loss, train_proj, train_orth = (v / train_size for v in (t_loss, t_proj, t_orth))

        model.eval()
        v_loss = v_proj = v_orth = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x, t, mu, u, dx = (b.to(device) for b in batch)
                Phi = model(x, t, mu, n_quad=n_quad_points)
                l_proj = loss_projection_lstsq(Phi, u, dx=dx)
                l_orth = loss_orthonormality(Phi, dx=dx)
                loss = l_proj + current_lambda * l_orth

                bsz = x.size(0)
                v_loss += loss.item() * bsz
                v_proj += l_proj.item() * bsz
                v_orth += l_orth.item() * bsz

        val_loss, val_proj, val_orth = (v / val_size for v in (v_loss, v_proj, v_orth))

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_total"].append(train_loss)
        history["val_total"].append(val_loss)
        history["train_proj"].append(train_proj)
        history["val_proj"].append(val_proj)
        history["train_orth"].append(train_orth)
        history["val_orth"].append(val_orth)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:3d}/{epochs} | Loss: {train_loss:.3e}/{val_loss:.3e} | "
                f"Proj: {train_proj:.3e}/{val_proj:.3e} | Orth: {train_orth:.3e}/{val_orth:.3e} | "
                f"LR: {current_lr:.2e} | lambda_orth: {current_lambda:.2e}"
            )

    print(f"Finished in {time.time() - start_time:.1f}s")
    return model, history
