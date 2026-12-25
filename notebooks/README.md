# Notebooks

Four Colab notebooks reproducing the ablations of the paper. Each imports the
method from `fbpinn_sparse_gn` and keeps in the notebook the parts a reader
should see: hyperparameters, Gramian assembly, solver launch, and the training
loop with live per-iteration output.

| # | Notebook | Benchmark | Linear solver | Needs |
|---|---|---|---|---|
| 1 | [`01_poisson_multiscale_direct.ipynb`](01_poisson_multiscale_direct.ipynb) | Multiscale Poisson | Sparse direct (cuDSS) | GPU + cuDSS |
| 2 | [`02_poisson_multiscale_iterative.ipynb`](02_poisson_multiscale_iterative.ipynb) | Multiscale Poisson | PCG + Schwarz preconditioners | GPU |
| 3 | [`03_mixed_elliptic_periodic.ipynb`](03_mixed_elliptic_periodic.ipynb) | Mixed elliptic, periodic coefficient | Sparse direct (cuDSS) | GPU + cuDSS + FEM reference |
| 4 | [`04_mixed_elliptic_diagonal.ipynb`](04_mixed_elliptic_diagonal.ipynb) | Mixed elliptic, diagonal coefficient | Sparse direct (cuDSS) | GPU + cuDSS + FEM reference |

Notebook 2 is pure JAX — its install cell does not even fetch cuDSS or Spineax —
so it is the one to start with, and the fallback whenever the direct-solver
stack will not build.

## If Spineax fails to build

Spineax compiles nanobind extensions against the jaxlib headers, so it breaks
whenever JAX moves past what its `dev` branch supports. The install cell prints
pip's real output and does **not** abort the notebook. Two ways forward:

1. **Pin JAX.** Set `JAX_PIN` at the top of the install cell to a version that
   worked, e.g. `JAX_PIN = "==0.8.0"`, delete the marker file
   (`!rm -f /content/.fbpinn_*_v*`) and re-run from the top.
2. **Use notebook 2**, which solves the same problem with PCG and needs none of
   that stack.

The package itself imports fine without cuDSS; only `make_direct_solve_stage`
raises, and it does so with an install message.

## Cell structure

Every notebook follows the same phases, one logical phase per cell, each with a
markdown header stating what it does and the equations it realises.

**Poisson notebooks (1, 2)**

| Part | Contents |
|---|---|
| 0–2 | Environment, installation, imports |
| A | Hyperparameters — the paper configuration, every knob in one place |
| B | Problem, paired initialisations, overlap contexts |
| C | Colourings: `C_blk`, `C_col`, `C_row` and the selected AD mode |
| D | Gramian assembly and the solver stage |
| E | Training — the explicit Gauss–Newton loop, live |
| F–H | Tables, convergence figure, fields (notebook 1) or PCG-iteration figure (notebook 2) |

**Mixed-elliptic notebooks (3, 4)**

| Part | Contents |
|---|---|
| 0–2 | Environment, installation, imports |
| A | Load the FEM reference, plot coefficient and reference solution |
| B | Hyperparameters |
| C | Coefficient, forcing, two-network initialisations, contexts |
| D | Colourings (row colouring acts on the three scalar rows per point) |
| E | Gramian assembly and the direct solver |
| F | Training — Gauss–Newton, live |
| G–I | Tables, convergence figure, solution and flux versus the reference |

## Running them

**Colab.** Open the notebook, set a **GPU runtime** (Runtime → Change runtime
type → A100 or L4), run from the top. The install cell pins NumPy/SciPy to
Colab's loaded versions, so no restart is needed; do not import JAX before it.

**Locally.** Skip the install cell and `pip install -e ".[notebooks]"` instead.

**Reference data** for notebooks 3 and 4: see [`../data/README.md`](../data/README.md).
Set `REFERENCE_ROOT` in Part A, or `$FBPINN_REFERENCE_DIR`, or mount Drive.

## Defaults and runtime

Defaults are the paper configuration, which is a serious run:

| Notebook | Problem size | Budget |
|---|---|---|
| 1, 2 | 64×64 subdomains, P = 200,704, N_Ω = 409,600 | 200 GN iterations × 3 overlaps × 5 seeds |
| 3, 4 | 40×40 subdomains, P = 260,800, N_Ω = 480,000 | 100 GN iterations × 5 seeds |

To try one quickly, shrink the hyperparameter cell: set `N_FREQ = 4`,
`SEEDS = (0,)`, `GN_ITERATIONS = 20` (or `K_DOM = 10`,
`QUADRATURE_CELL_STRIDE = 8` for notebooks 3 and 4).

## Committing notebooks

Strip execution output before committing, so the repository stays small and
diffs stay readable:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
