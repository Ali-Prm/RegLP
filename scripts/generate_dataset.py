"""Generate the training snapshot dataset for the parametrized inviscid Burgers
benchmark (Section 4.1 of the paper): a piecewise-constant IC with amplitude
mu1 and inflow boundary value mu2, sampled on a uniform grid over
P = [-0.5, 0.5] x [0, 1].

Usage:
    python scripts/generate_dataset.py --out data/simulation_data.pkl
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reglp.fom import create_u0, solve_fom  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/simulation_data.pkl")
    p.add_argument("--M", type=int, default=256, help="number of FV cells")
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--nu", type=float, default=0.0)
    p.add_argument("--n-mu1", type=int, default=10)
    p.add_argument("--n-mu2", type=int, default=10)
    p.add_argument("--outflow", type=float, default=1.6)
    args = p.parse_args()

    mu1_vals = np.linspace(-0.5, 0.5, args.n_mu1)
    mu2_vals = np.linspace(0.0, 1.0, args.n_mu2)

    simulation_data = []
    for mu1 in mu1_vals:
        for mu2 in mu2_vals:
            u0_func = create_u0(0.3, 0.7, 1 + mu1, 0.5)
            g1_func = lambda t, fin=mu2: fin  # noqa: E731
            g2_func = lambda t, fout=args.outflow: fout  # noqa: E731

            U, x, _, tg = solve_fom(args.M, u0_func, g1_func, g2_func, dt=None, nu=args.nu, T=args.T, CFL=0.5)

            simulation_data.append(
                {
                    "U": U.astype(np.float32),
                    "x": x.astype(np.float32),
                    "tg": np.array(tg, dtype=np.float32),
                    "param_vector": np.array([mu1, mu2], dtype=np.float32),
                }
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(simulation_data, f)

    print(f"Wrote {len(simulation_data)} simulations to {args.out}")


if __name__ == "__main__":
    main()
