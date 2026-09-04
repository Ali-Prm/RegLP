"""Train a ROMBasisNet (Reg-LP) on a pre-generated dataset.

Usage:
    python scripts/train.py --data data/simulation_data.pkl --K 12 --out checkpoints/r12_w40_d5.pth
"""
import argparse
import os
import pickle
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reglp.model import ROMBasisNet  # noqa: E402
from reglp.train import piecewise_lambda_schedule, train_rom_basis  # noqa: E402
from reglp.viz import plot_training_history  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/simulation_data.pkl")
    p.add_argument("--out", default="checkpoints/model.pth")
    p.add_argument("--K", type=int, default=12, help="basis dimension")
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--width", type=int, default=40)
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-quad", type=int, default=3)
    p.add_argument("--num-params", type=int, default=2)
    p.add_argument("--lambda-a", type=float, default=1e-6)
    p.add_argument("--lambda-b", type=float, default=2e-6)
    p.add_argument("--lambda-c", type=float, default=3e-6)
    p.add_argument("--lambda-x1", type=int, default=None, help="defaults to epochs")
    p.add_argument("--lambda-x2", type=int, default=None, help="defaults to epochs")
    p.add_argument("--plot", default=None, help="optional path to save loss-curve figure")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)

    with open(args.data, "rb") as f:
        simulation_data = pickle.load(f)

    x1 = args.lambda_x1 if args.lambda_x1 is not None else args.epochs
    x2 = args.lambda_x2 if args.lambda_x2 is not None else args.epochs
    lambda_func = piecewise_lambda_schedule(args.lambda_a, args.lambda_b, args.lambda_c, x1, x2)

    model = ROMBasisNet(
        K=args.K,
        num_params=args.num_params,
        depth_basis=args.depth,
        width_basis=args.width,
        act_func1=nn.Tanh(),
        act_func2=nn.Identity(),
    )

    model, history = train_rom_basis(
        model,
        simulation_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lambda_func=lambda_func,
        n_quad_points=args.n_quad,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Saved model weights to {args.out}")

    if args.plot:
        os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
        plot_training_history(history, out_path=args.plot)
        print(f"Saved training curves to {args.plot}")


if __name__ == "__main__":
    main()
