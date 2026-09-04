"""Render a GIF comparing FOM vs Reg-LP (and optionally POD-G) online solutions.

Usage:
    python scripts/make_animation.py --ckpt checkpoints/r12_w40_d5.pth --K 12 \
        --mu1 0.42 --mu2 0.98 --out results/burgers_reglp.gif
"""
import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reglp.fom import create_u0, solve_fom  # noqa: E402
from reglp.model import ROMBasisNet  # noqa: E402
from reglp.online import online_rom_reglp  # noqa: E402
from reglp.viz import animate_comparison  # noqa: E402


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
    p.add_argument("--stride", type=int, default=8, help="frame stride (higher = fewer frames)")
    p.add_argument("--fps", type=int, default=10, help="playback speed; lower = slower animation")
    p.add_argument("--out", default="results/burgers_reglp.gif")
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
    U_rom, _, tg_rom = online_rom_reglp(
        model, u0_func, g1_func, g2_func, args.dt, args.nu, args.T, param_vector, args.M, n_quad=args.n_quad
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    animate_comparison(
        x_fom, tg_fom, {"FOM": U_fom, f"Reg-LP (K={args.K})": U_rom},
        out_path=args.out, stride=args.stride, fps=args.fps,
        ylabel="u(x, t)", title_prefix="Inviscid Burgers  —  ", figsize=(6.2, 4.4),
    )
    print(f"Saved animation to {args.out}")


if __name__ == "__main__":
    main()
