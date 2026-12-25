# Notebooks

Four Colab notebooks reproducing the ablations of the paper. Each one imports
the method from `fbpinn_sparse_gn` and keeps in the notebook the parts a reader
should see: hyperparameters, Gramian assembly, solver launch, and the training
loop with live output.

| # | Notebook | Benchmark | Linear solver |
|---|---|---|---|
| 1 | `01_poisson_multiscale_direct.ipynb` | Multiscale Poisson | Sparse direct (cuDSS) |
| 2 | `02_poisson_multiscale_iterative.ipynb` | Multiscale Poisson | PCG + Schwarz preconditioners |
| 3 | `03_mixed_elliptic_periodic.ipynb` | Mixed elliptic, periodic coefficient | Sparse direct (cuDSS) |
| 4 | `04_mixed_elliptic_diagonal.ipynb` | Mixed elliptic, diagonal coefficient | Sparse direct (cuDSS) |

## Shared cell structure

Every notebook follows the same phases, one logical phase per cell, each with a
short markdown header stating what it does and the equations it realises:

1. **Environment** — XLA memory fraction, float64 switch.
2. **Installation** — package + JAX/CUDA + cuDSS/Spineax, no kernel restart.
3. **Imports** — and a printed version/device banner.
4. **Hyperparameters** — the paper configuration by default, every knob in one
   place.
5. **Decomposition and model** — subdomain grid, local networks, collocation
   budget.
6. **Problem and context** — PDE, hard constraint, residual, diagnostics.
7. **Colourings** — `C_blk`, `C_col`, `C_row` and the selected AD mode, printed
   before any training.
8. **Gramian and solver** — recipe, assembler, solve stage, line search.
9. **Training** — the explicit Gauss&ndash;Newton loop with a live per-iteration
   line, then the Adam baseline.
10. **Tables** — per-iteration and per-run CSVs.
11. **Convergence figures** — the row-by-metric grid of the paper.
12. **Solution vs. reference** — fields and pointwise error.

## Running them

**Colab.** Open the notebook, choose a GPU runtime, run from the top. The
install cell pins NumPy/SciPy to Colab's loaded versions, so no restart is
needed; do not import JAX before it.

**Locally.** Skip the install cell and `pip install -e ".[notebooks]"` instead.
Notebooks 3 and 4 additionally need the FEM references — see
[`../data/README.md`](../data/README.md).

Without cuDSS, notebooks 1, 3 and 4 can be switched to the iterative solver by
following notebook 2.

## Committing notebooks

Strip execution output before committing, so the repository stays small and
diffs stay readable:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
