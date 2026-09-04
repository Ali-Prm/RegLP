# Reg-LP: Regularized Learning-Based Projection ROMs

Reference implementation of **Reg-LP**, a regularized learning-based projection method for
reduced-order modeling of advection-dominated PDEs, applied to the inviscid Burgers equation.

> Regularization Matters for the Stability of Learning-Based Projection Methods in
> Reduced-Order Models for Advection-Dominated Problems
> [preprint (SSRN)](https://ssrn.com/abstract=6758469)

<p align="center">
  <img src="results/burgers_reglp_k12.gif" width="480" alt="FOM vs Reg-LP online solution" />
</p>
<p align="center"><em>FOM (red) vs. the online Reg-LP reduced-order solution (black dashed,
K=12 learned basis) for an unseen test parameter μ=(0.42, 0.98) — the checkpoint in
<code>checkpoints/r12_w40_d5_tanh_dict.pth</code>. The moving shock and rarefaction fan are
tracked with no visible oscillations, at ~1.8&times;10⁻³ average relative L² error.</em></p>

<p align="center">
  <img src="results/loss_curves.png" width="640" alt="Training loss curves" />
</p>
<p align="center"><em>Training history for that checkpoint: the projection loss L_proj (left)
and the orthonormality regularizer L_orth (right), Eq. (18) in the paper, over 1500 epochs with
the piecewise λ_orth schedule.</em></p>

## What this is

Projection-based ROMs for advection-dominated PDEs are hard: a fixed linear basis needs many
modes to track moving shocks and rarefactions (slow Kolmogorov n-width decay), and even a good
*time-dependent* basis can produce an ill-conditioned online projection that injects spurious
oscillations. Reg-LP addresses both problems by training a neural network
Ψ<sub>θ</sub>(x, t, μ) that outputs a **local, time- and parameter-dependent basis**, using a
loss with two terms:

- **Projection loss** `L_proj` — the weighted L² best-approximation error of projecting FOM
  snapshots onto the learned subspace (the POD optimality principle, solved as a weighted
  least-squares problem).
- **Orthonormality regularizer** `L_orth` — penalizes deviation of the discrete Gram matrix
  `Ψᵀ M Ψ` from the identity, which keeps the learned basis full-rank and well-conditioned
  *without* a post-hoc QR step.

At each online (forward-Euler) step, the basis is re-evaluated at the new time, weighted-QR
orthonormalized, and the FOM update is Galerkin-projected onto it. Because the projection is
provably non-expansive when `L_orth` is small, the online stage inherits stability properties
(entropy stability, near-TVD behavior) from the full-order Godunov scheme — see the paper for the
error and stability analysis. On the Burgers benchmark, Reg-LP achieves near-oscillation-free
online solutions with errors up to an order of magnitude smaller than two recent
learning-based-projection baselines, and its accuracy transfers to spatial resolutions unseen
during training.

## Repository layout

```
src/reglp/
  fom.py        FOM: Godunov finite-volume Burgers solver (explicit advection / implicit diffusion)
  dataset.py    SnapshotDataset / collate_fn / POD snapshot subsampling
  model.py      ROMBasisNet: the Ψ_θ(x, t, μ) basis network (quadrature-integrated cell averages)
  losses.py     L_proj (weighted least squares) and L_orth (Gram-matrix regularizer)
  train.py      Training loop + adaptive λ_orth schedule
  basis.py      Basis evaluation on a grid + weighted QR orthonormalization
  online.py     Online ROM stage: Reg-LP (moving basis) and POD-Galerkin (fixed basis) baseline
  metrics.py    Relative L2 error, projection-only error, rank/conditioning, TVD, entropy
  viz.py        Static plots + GIF animations (FOM vs ROM)

scripts/
  generate_dataset.py   Build the training snapshot set over μ = (μ1, μ2)
  train.py               Train a ROMBasisNet and save checkpoint + loss curves
  evaluate.py             Run FOM + online Reg-LP for a test μ, report error, save a plot
  make_animation.py       Render a FOM-vs-Reg-LP comparison GIF

notebooks/    Cleaned demo notebook (data → train → online ROM → figures)
results/      Saved figures / animations (README assets)
checkpoints/  Pretrained weights (K=12, depth=5, width=40, tanh) used for the animation above
```

A pretrained checkpoint is included at `checkpoints/r12_w40_d5_tanh_dict.pth` (state dict only,
33 KB) so you can reproduce the animation above without retraining:

```bash
python scripts/make_animation.py --ckpt checkpoints/r12_w40_d5_tanh_dict.pth \
    --K 12 --depth 5 --width 40 --mu1 0.42 --mu2 0.98 \
    --stride 8 --fps 10 --out results/burgers_reglp_k12.gif
```

The original research code (three notebooks plus one long `burgers_utils.py`) is refactored here
into the pipeline stages above. A handful of exploratory solver variants from the original
notebooks (LSPG-style residual minimization, an autodiff "project-then-discretize" scheme with an
explicit `dΨ/dt` term) are **not** ported — `online.py` keeps the single online formulation
(Eq. 21 in the paper, weighted-QR re-orthonormalization at each step) that produced every figure
and table in the paper.

## Problem setup

1D parametrized inviscid Burgers on Ω = (0, 1), t ∈ [0, 1]:

```
∂_t u + ∂_x (u²/2) = 0
u(x, 0; μ) = 1 + μ1  for 0.3 < x < 0.7,  else 0.5
u(0, t; μ) = μ2                                  (inflow)
```

with μ = (μ1, μ2) ∈ [-0.5, 0.5] × [0, 1]. The jumps at x = 0.3, 0.7 generate a shock and a
rarefaction fan; the inflow μ2 can add a third wave. FOM: first-order Godunov finite-volume, 256
cells, CFL = 0.5.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .          # optional: installs `reglp` so scripts can `import reglp`

# 1. Generate training snapshots over a grid of (μ1, μ2)
python scripts/generate_dataset.py --out data/simulation_data.pkl --n-mu1 10 --n-mu2 10

# 2. Train a basis network (K = basis dimension)
python scripts/train.py --data data/simulation_data.pkl --K 12 --depth 5 --width 40 \
    --epochs 1500 --out checkpoints/r12_w40_d5.pth --plot results/loss_curves.png

# 3. Evaluate online ROM accuracy for an unseen parameter
python scripts/evaluate.py --ckpt checkpoints/r12_w40_d5.pth --K 12 --depth 5 --width 40 \
    --mu1 0.42 --mu2 0.98 --out results/comparison_mu1_0.42.png

# 4. Render a FOM-vs-Reg-LP animation
python scripts/make_animation.py --ckpt checkpoints/r12_w40_d5.pth --K 12 --depth 5 --width 40 \
    --mu1 0.42 --mu2 0.98 --out results/burgers_reglp.gif
```

Or work through `notebooks/` for the same pipeline with inline plots, including the POD-Galerkin
baseline and the basis-quality / TVD / entropy diagnostics from Section 4 of the paper.

## Method summary

| Component | File | Paper reference |
|---|---|---|
| Basis network Ψ_θ(x,t,μ) | `model.py` | Sec. 3.1, Eq. 6–9 |
| Projection loss `L_proj` | `losses.py` | Sec. 3.2, Eq. 12–15 |
| Orthonormality loss `L_orth` | `losses.py` | Sec. 3.2, Eq. 16–17 |
| Training objective `J = L_proj + λ·L_orth` | `train.py` | Eq. 18 |
| Online forward-Euler + Galerkin projection | `online.py` | Sec. 3.3, Eq. 19–21 |
| Error bound / entropy stability | (analysis only, see paper) | Sec. 3.3, Appendix A–B |

## Results (from the paper)

- Relative L² errors up to **an order of magnitude smaller** than two recent learning-based
  projection ROM baselines, across basis dimensions K ∈ {4, 16}.
- Learned bases stay **full-rank with Gram-matrix condition numbers ≈ 1** throughout the
  simulation, with no post-hoc QR needed online.
- Accuracy is **robust to unseen spatial resolutions** (trained at N_δ = 256, evaluated at
  N_δ ∈ {200, 300, 400, 500}).
- Empirical **entropy stability** and **TVD** diagnostics are consistent with the theoretical
  guarantees (Sec. 4.6).

See the [paper](https://ssrn.com/abstract=6758469) for the full comparison tables, convergence
plots, and the LWR traffic-flow extension (Appendix C).

## Citation

```bibtex
@techreport{reglp2026,
  title  = {Regularization Matters for the Stability of Learning-Based Projection Methods
            in Reduced-Order Models for Advection-Dominated Problems},
  year   = {2026},
  note   = {Preprint},
  url    = {https://ssrn.com/abstract=6758469}
}
```
