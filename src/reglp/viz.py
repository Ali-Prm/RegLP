"""Plotting and animation helpers.

`animate_solution` / `animate_comparison` render matplotlib animations and save
them as GIF (via Pillow) so they can be embedded directly in the README and
don't require a Jupyter kernel to view.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_solution(x, tg, data, out_path=None, title="", ylabel="u(x,t)", figsize=(7, 4.5), fps=30, stride=1):
    """Animates a single [Nx, Nt] snapshot matrix as a line plot over time.

    If ``out_path`` is given, saves a GIF there and returns the path; otherwise
    returns the (fig, anim) objects for interactive display.
    """
    x, tg, data = np.asarray(x), np.asarray(tg), np.asarray(data)
    frames = range(0, data.shape[1], stride)

    fig, ax = plt.subplots(figsize=figsize)
    (line,) = ax.plot(x, data[:, 0], color="k", lw=2)
    ax.set_xlim(x.min(), x.max())
    pad = 0.05 * (data.max() - data.min() + 1e-12)
    ax.set_ylim(data.min() - pad, data.max() + pad)
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    txt = ax.set_title(title)

    def update(i):
        line.set_ydata(data[:, i])
        txt.set_text(f"{title}  t = {tg[i]:.3f}")
        return line, txt

    anim = FuncAnimation(fig, update, frames=frames, blit=False)

    if out_path is not None:
        anim.save(out_path, writer=PillowWriter(fps=fps))
        plt.close(fig)
        return out_path
    return fig, anim


def animate_comparison(
    x,
    tg,
    series: dict,
    out_path=None,
    ylabel="u(x,t)",
    figsize=(7, 4.5),
    fps=30,
    stride=1,
    styles=None,
):
    """Animates several [Nx, Nt] snapshot matrices sharing the same grid/time,
    e.g. {'FOM': U_fom, 'Reg-LP': U_rom, 'POD-G': U_pod}.
    """
    x, tg = np.asarray(x), np.asarray(tg)
    names = list(series.keys())
    default_styles = [
        {"color": "r", "lw": 2.0, "ls": "-"},
        {"color": "k", "lw": 2.0, "ls": "--"},
        {"color": "b", "lw": 1.5, "ls": ":"},
    ]
    styles = styles or {n: default_styles[i % len(default_styles)] for i, n in enumerate(names)}

    all_vals = np.concatenate([np.asarray(v) for v in series.values()])
    frames = range(0, next(iter(series.values())).shape[1], stride)

    fig, ax = plt.subplots(figsize=figsize)
    lines = {}
    for name in names:
        (line,) = ax.plot(x, series[name][:, 0], label=name, **styles[name])
        lines[name] = line

    ax.set_xlim(x.min(), x.max())
    pad = 0.05 * (all_vals.max() - all_vals.min() + 1e-12)
    ax.set_ylim(all_vals.min() - pad, all_vals.max() + pad)
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    txt = ax.set_title("")

    def update(i):
        for name in names:
            lines[name].set_ydata(series[name][:, i])
        txt.set_text(f"t = {tg[i]:.3f}")
        return list(lines.values()) + [txt]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)

    if out_path is not None:
        anim.save(out_path, writer=PillowWriter(fps=fps))
        plt.close(fig)
        return out_path
    return fig, anim


def plot_training_history(history: dict, out_path=None):
    """Plots the projection / orthonormality loss curves from `train_rom_basis`."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(history["train_proj"], label="Train")
    axes[0].plot(history["val_proj"], label="Val", linestyle="--")
    axes[0].set_title("Projection loss")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["train_orth"], label="Train")
    axes[1].plot(history["val_orth"], label="Val", linestyle="--")
    axes[1].set_title("Orthonormality loss")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path
    return fig, axes
