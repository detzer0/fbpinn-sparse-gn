<!-- Repository hero: Figure 1 of the paper. -->
<p align="center">
  <img src="docs/assets/structural_sparsity.png" alt="Block sparsity patterns of the FBPINN residual Jacobian (left) and of the corresponding Gauss--Newton Gramian (right)" width="92%">
</p>

<h1 align="center">Block-Sparse Gauss&ndash;Newton Optimization of FBPINNs</h1>

<p align="center">
  <em>Second-order training of finite basis physics-informed neural networks, at the cost of a sparse linear solve.</em>
</p>

<p align="center">
  <a href="#installation">Installation</a> &middot;
  <a href="#notebooks">Notebooks</a> &middot;
  <a href="#how-it-works">How it works</a> &middot;
  <a href="#repository-layout">Layout</a> &middot;
  <a href="#reference-data">Reference data</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## Overview

Finite basis physics-informed neural networks (FBPINNs) cover the domain with
overlapping subdomains, each carrying its own small network, combined through a
partition of unity. That construction has a consequence this repository is built
around: **a collocation point only sees the few subdomains whose window is
nonzero there.** The residual Jacobian is therefore block sparse, and so is the
Gauss&ndash;Newton Gramian — exactly the structure in the figure above.

This package exploits that structure end to end:

* the Jacobian is never formed densely, but evaluated **compressed** with a
  structurally orthogonal colouring and decompressed in place;
* the Gramian `G = JᵀJ` is assembled **block by block**, storing only the upper
  block triangle;
* the damped system `(JᵀJ + μI) s = Jᵀr` is solved either by a **sparse direct**
  Cholesky (cuDSS) or by **PCG** with additive Schwarz preconditioners.

The result is a Gauss&ndash;Newton step whose cost is governed by the overlap
geometry rather than by the parameter count, and which reaches accuracies
first-order methods do not reach on the same problems in the same wall time.

> **Status.** Reference implementation accompanying the preprint. The Poisson and
> mixed-elliptic benchmarks are complete; the Stokes benchmark is maintained
> separately by a co-author and will be added later.

---

## Installation

```bash
git clone https://github.com/detzer0/fbpinn-sparse-gn.git
cd fbpinn-sparse-gn
pip install -e .
```

All experiments in the paper were run on an NVIDIA A100. The two pieces to add
for a GPU run are:

```bash
# GPU (CUDA 12)
pip install "jax[cuda12]"

# Sparse direct solver: NVIDIA cuDSS, reached from JAX through Spineax
pip install nvidia-cudss-cu12
pip install --no-build-isolation git+https://github.com/johnviljoen/spineax.git@dev

# Notebook extras (pandas, IPython)
pip install -e ".[notebooks]"
```

Without cuDSS everything still works through the **iterative** solver
(`make_iterative_solve_stage`), which is pure JAX.

---

## Quickstart

One Gauss&ndash;Newton iteration, in the order the stages actually run:

```python
import jax, jax.numpy as jnp, numpy as np
from fbpinn_sparse_gn import (
    FCN, build_decomposition, compute_colorings, build_sparse_ad_objects,
    prepare_block_gramian_recipe, make_block_gramian_blocks_assembler,
    make_iterative_solve_stage, make_line_search_update,
)
from fbpinn_sparse_gn.problems import poisson

jax.config.update("jax_enable_x64", True)

n_dom, delta = np.array([16, 16]), 2.0
m, N_pts = 256, 256 * 100

params  = FCN.init_params([2, 12, 1], m, jax.random.PRNGKey(0))
problem = poisson.make_frequency_problem(n_freq=4)

# Context: decomposition, zonal cloud, residual, loss, diagnostics.
ctx = poisson.build_context(
    delta, problem=problem, n_dom=n_dom, params_template=params,
    network=FCN, activation=jnp.tanh, layer_sizes=[2, 12, 1], N_pts=N_pts,
)

# Colourings and the compressed-AD stage (forward or reverse, "auto" picks).
colorings = compute_colorings(
    ctx["cloud"]["takes_np"], n_dom, ctx["block_size"], delta, ad_mode="auto"
)
ad = build_sparse_ad_objects(
    takes_np=ctx["cloud"]["takes_np"], m=m, block_size=ctx["block_size"],
    residual_unscaled_flat=ctx["residual_unscaled_flat"], ravel=ctx["ravel"],
    residual_scale=ctx["residual_scale"], colorings=colorings,
)

# Block Gramian + iterative solver + line search.
recipe   = prepare_block_gramian_recipe(ctx["cloud"]["takes_np"], m, ctx["block_size"])
assemble = make_block_gramian_blocks_assembler(recipe)
solve, _ = make_iterative_solve_stage(recipe, n_dom, preconditioner_type="king")
line_search, _ = make_line_search_update(
    loss_fn=ctx["loss_tree"], dtype=ctx["cloud"]["X"].dtype, method="grid"
)

for k in range(100):
    loss, J_data, r = ad["sparse_ad_stage"](params)   # compressed Jacobian
    jt_r            = ad["rhs_stage"](J_data, r)      # gradient  Jᵀr
    blocks          = assemble(J_data, 1e-3)          # Gramian   JᵀJ + μI
    step, *_        = solve(jt_r, blocks)             # linear solve
    params, eta, loss = line_search(                  # step size
        params, ctx["unravel"](step), current_loss=loss,
        descent_measure=jnp.vdot(jt_r, step),
    )
```

Swap `make_iterative_solve_stage` for `make_direct_solve_stage` (plus
`prepare_block_jtj_recipe` / `make_damped_block_jtj_assembler`) to use cuDSS.

---

## Notebooks

Four self-contained Colab notebooks reproduce the ablations of the paper. Each
imports the heavy lifting from this package and keeps the parts a reader should
*see* — hyperparameters, Gramian assembly, solver launch, and the training loop
with live output — in the notebook itself.

| # | Notebook | Benchmark | Linear solver | |
|---|----------|-----------|---------------|---|
| 1 | [`01_poisson_multiscale_direct.ipynb`](notebooks/01_poisson_multiscale_direct.ipynb) | Multiscale Poisson | Sparse direct (cuDSS) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/detzer0/fbpinn-sparse-gn/blob/main/notebooks/01_poisson_multiscale_direct.ipynb) |
| 2 | [`02_poisson_multiscale_iterative.ipynb`](notebooks/02_poisson_multiscale_iterative.ipynb) | Multiscale Poisson | PCG + Schwarz preconditioners | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/detzer0/fbpinn-sparse-gn/blob/main/notebooks/02_poisson_multiscale_iterative.ipynb) |
| 3 | [`03_mixed_elliptic_periodic.ipynb`](notebooks/03_mixed_elliptic_periodic.ipynb) | Mixed elliptic, periodic coefficient | Sparse direct (cuDSS) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/detzer0/fbpinn-sparse-gn/blob/main/notebooks/03_mixed_elliptic_periodic.ipynb) |
| 4 | [`04_mixed_elliptic_diagonal.ipynb`](notebooks/04_mixed_elliptic_diagonal.ipynb) | Mixed elliptic, diagonal coefficient | Sparse direct (cuDSS) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/detzer0/fbpinn-sparse-gn/blob/main/notebooks/04_mixed_elliptic_diagonal.ipynb) |

All four follow the same phase structure, one logical phase per cell:
**environment → install → imports → hyperparameters → problem & context →
colourings → Gramian & solver → training (live) → tables →
convergence figures → solution vs. reference.**

Notebook 2 is pure JAX, so it runs without the cuDSS stack. Defaults reproduce
the paper configuration — see [`notebooks/README.md`](notebooks/README.md) for
how to shrink one for a quick trial.

---

## How it works

### The structural object: active sets

Zonal sampling draws the collocation cloud zone by zone, a *zone* being a cell
on which the set of active subdomains is constant. It returns `takes`, the
padded array of active subdomain ids per residual row. Everything else is
derived from `takes`, and it never changes during training:

```
takes ──┬─► Jacobian sparsity pattern      (which blocks a row touches)
        ├─► block colouring   → forward-mode seeds
        ├─► row colouring     → reverse-mode cotangents
        └─► Gramian block pattern          (which block pairs are nonzero)
```

### Compressed sparse AD

| | Forward mode | Reverse mode |
|---|---|---|
| Colour | parameter blocks | residual rows |
| Rule | a row touches ≤ 1 block per colour | rows of a colour have disjoint supports |
| Count | `C_col = C_blk · n`, `C_blk = ⌈δ⌉ᵈ` | `C_row` from a greedy pass |
| Scales with | network width `n` | overlap geometry only |
| Cost | `C_col` JVPs | `C_row` VJPs |

`ad_mode="auto"` picks whichever needs fewer colours. Both counts are known
before training, because the cloud is fixed. Both produce the **same**
membership-major `J_data`, consumed unchanged by `Jᵀr` and by the Gramian — no
scalar COO pattern is ever built.

### Linear solvers

| Branch | Storage | When |
|---|---|---|
| `direct` | upper-triangular scalar CSR | fill-in affordable, high accuracy wanted |
| `iterative` | dense upper block pairs `(n_pairs, n, n)` | no global factorisation; needs a good preconditioner |

Preconditioners are additive Schwarz on the Cartesian block graph:
`block_jacobi` (single block), `cross` (`‖a_β − a_α‖₁ ≤ 1`), `king`
(`‖a_β − a_α‖_∞ ≤ 1`) and `block_schwarz` (disjoint tiles). Richer patches cut
the iteration count but cost time and retained factor memory — use
`estimate_additive_schwarz_factor_storage` before committing to `king`.

### Notation

| Paper | Code | Meaning |
|---|---|---|
| `K` | `m`, `prod(n_dom)` | number of subdomains |
| `n` | `block_size` | parameters per subdomain |
| `P` | `n_total` | total parameters, `K·n` |
| `N_Ω` | `N_pts` | collocation points |
| `N_eq` | `residual_components_per_point` | equations per point |
| `δ` | `overlap_ratio` | overlap ratio |
| `T_q` | row of `takes` | active set of residual row `q` |
| `μ` | `mu` | Gauss&ndash;Newton damping |
| `η_k` | `accepted_step` | line-search step size |
| `C_blk`, `C_col`, `C_row` | `num_block_colors`, `num_fwd_colors`, `num_rev_colors` | colour counts |
| `B_fwd` | `fwd_jvp_batch_size` | JVPs per forward pass |
| `ε_CG`, `m_max` | `cg_tol`, `cg_maxiter` | PCG stopping rule |
| `λ_flux` | `flux_weight` | FOSLS constitutive weight |

Fuller version with cross-references: [`docs/notation.md`](docs/notation.md).

---

## Repository layout

```
fbpinn-sparse-gn/
├── src/fbpinn_sparse_gn/
│   ├── decomposition.py     overlapping partition, windows, zonal sampling, active sets
│   ├── networks.py          local subdomain networks (FCN)
│   ├── model.py             FBPINN evaluation at one point
│   ├── derivatives.py       spatial operators for the residual
│   ├── coloring.py          row and column colourings
│   ├── sparse_ad.py         forward/reverse compressed Jacobian stages
│   ├── compressed_ad.py     decompression recipes, Jᵀr assembly
│   ├── gramian.py           block-sparse JᵀJ (CSR and dense block pairs)
│   ├── krylov.py            preconditioned conjugate gradients
│   ├── preconditioners.py   block Jacobi, cross/king Schwarz, tiled Schwarz
│   ├── solvers.py           direct (cuDSS) and iterative solve stages
│   ├── gn_utils.py          parameter packing, line search
│   ├── training.py          timing, bookkeeping, first-order baseline
│   ├── references.py        stored FEM reference loader
│   ├── plotting.py          decomposition, convergence and field figures
│   ├── problems/
│   │   ├── poisson.py       multiscale Poisson
│   │   └── mixed_elliptic.py  oscillatory coefficients, mixed FOSLS form
│   └── fbpinn.py            compatibility shim (old import path)
├── notebooks/               the four Colab ablations
├── data/                    reference solutions (fetched, not tracked)
├── docs/                    notation, reference data, migration notes
├── figures/                 generated figures
├── scripts/                 reference-data download helper
└── tests/                   pytest suite (no GPU required)
```

---

## Reference data

The mixed-elliptic benchmarks are validated against stored P1 FEM references
(≈370 MB), which are **not** tracked in git. The loader resolves them
automatically from an explicit path, `$FBPINN_REFERENCE_DIR`, `./data/reference`,
or a mounted Google Drive:

```python
from fbpinn_sparse_gn import load_fem_reference

reference = load_fem_reference("periodic")   # or "diagonal"
print(reference.summary())
```

See [`data/README.md`](data/README.md) for the hosting options and the exact
array layout.

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite is lightweight and needs no cuDSS, so it runs anywhere in under a
minute. It covers the structural invariants the method rests on: the `takes`
contract, partition of unity, colouring orthogonality, both AD modes against a
dense Jacobian, both Gramian storages against a dense Gramian, PCG with every
preconditioner, and a Gauss&ndash;Newton step that actually descends.

---

## Citation

```bibtex
@article{blocksparsegn,
  title   = {Block-sparse Gauss--Newton optimization of finite basis
             physics-informed neural networks},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

---

## Acknowledgements

Sparse direct solves use [NVIDIA cuDSS](https://docs.nvidia.com/cuda/cudss/)
through the [Spineax](https://github.com/johnviljoen/spineax) interface; the
sparse reverse-mode AD design draws on ASDEX. Built with
[JAX](https://github.com/jax-ml/jax).

## License

[MIT](LICENSE).
