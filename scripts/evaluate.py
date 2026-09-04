"""Evaluate a trained Reg-LP model on a test parameter: run the FOM and the
online ROM, report the relative L2 error, and save a comparison plot.

Usage:
    python scripts/evaluate.py --ckpt checkpoints/r12_w40_d5.pth --K 12 \
        --mu1 0.42 --mu2 0.98 --out results/eval_mu1_0.42.png
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reglp.fom import create_u0, solve_fom  # noqa: E402
from reglp.metrics import compute_relative_error  # noqa: E402
from reglp.model import ROMBasisNet  # noqa: E402
from reglp.online import online_rom_reglp  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--width", type=int, default=40)
    p.add_argument("--num-params", type=int, default=2)
    p.add_argument("--mu1", type=float, default=0.42)
    p.add_argument("--mu2", type=float, default=0.98)
    p.add_argument("--M", type=int, default=256)
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--nu", type=float, default=0.0)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--n-quad", type=int, default=10)
    p.add_argument("--t-idx", type=int, default=400, help="time index for the snapshot plot")
    p.add_argument("--out", default="results/comparison.png")
    args = p.parse_args()

    model = ROMBasisNet(
        K=args.K, num_params=args.num_params, depth_basis=args.depth,
        width_basis=args.width, act_func1=nn.Tanh(), act_func2=nn.Identity(),
    )
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    param_vector = [args.mu1, args.mu2]
    u0_func = create_u0(0.3, 0.7, 1 + args.mu1, 0.5)
    g1_func = lambda t, fin=args.mu2: fin  # noqa: E731
    g2_func = lambda t, fout=1.6: fout  # noqa: E731

    U_fom, x_fom, _, tg_fom = solve_fom(args.M, u0_func, g1_func, g2_func, dt=args.dt, nu=args.nu, T=args.T)
    U_rom, alpha_rom, tg_rom = online_rom_reglp(
        model, u0_func, g1_func, g2_func, args.dt, args.nu, args.T, param_vector, args.M, n_quad=args.n_quad
    )

    res = compute_relative_error(U_fom, U_rom, x_fom)
    print(f"mu=({args.mu1}, {args.mu2}) | avg relative L2 error: {res['avg_rel_error']:.3e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    t_idx = min(args.t_idx, U_fom.shape[1] - 1)
    axes[0].plot(x_fom, U_fom[:, t_idx], "r", lw=2, label="FOM")
    axes[0].plot(x_fom, U_rom[:, t_idx], "k--", lw=2, label="Reg-LP")
    axes[0].set_title(f"snapshot at t={tg_fom[t_idx]:.2f}")
    axes[0].set_xlabel("x")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(tg_fom, res["errors_time"], "k")
    axes[1].set_title("relative L2 error vs time")
    axes[1].set_xlabel("t")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved comparison plot to {args.out}")


if __name__ == "__main__":
    main()
