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

The usual cause is the **cuDSS version**. Spineax's `CMakeLists.txt` searches for
`libcudss.so.0`, `.12` or `.13`; cuDSS 1.x ships `libcudss.so.1`, which that list
does not match, and the configure step dies with

```
CMake Error at CMakeLists.txt:113 (find_library):
  Could not find ENV_CUDSS_PATH using the following names: cudss, libcudss,
  libcudss.so, libcudss.so.0, libcudss.so.13, libcudss.so.12
```

The install cell handles this two ways: it pins `CUDSS_PIN =
"nvidia-cudss-cu12<1.0"`, and it locates `libcudss.so` wherever the wheel put it
and passes `-DENV_CUDSS_PATH=<path>` to CMake, which makes `find_library()` skip
its name list entirely.

If it still fails, the cell prints pip's verbose output and keeps going rather
than aborting. Then:

1. Try a different `CUDSS_PIN` at the top of the install cell, delete the marker
   (`!rm -f /content/.fbpinn_*_v*`) and re-run from the top.
2. Try `JAX_PIN`, also at the top, if the error is a compile failure rather than
   a missing library.
3. Use **notebook 2**, which needs none of this stack.

At runtime the package calls `ctypes.CDLL(libcudss, RTLD_GLOBAL)` before
importing Spineax, because the wheel does not put cuDSS on the loader path.
`fbpinn_sparse_gn.solvers.find_cudss_library()` reports where it found it.

## Cell structure

Every notebook follows the same phases, one logical phase per cell, each with a
markdown header stating what it does and the equations it realises.

**Poisson notebooks (1, 2)**

| Part | Contents |
|---|---|
| 0–2 | Environment, installation, imports |
| A | Hyperparameters — one configuration, every knob in one place |
| B | Problem and context |
| C | Colourings: `C_blk`, `C_col`, `C_row` and the selected AD mode |
| D | Gramian assembly and the solver stage |
| E | Training — the explicit Gauss–Newton loop, live |
| F–H | Table, convergence figure, and fields (notebook 1) |

**Mixed-elliptic notebooks (3, 4)**

| Part | Contents |
|---|---|
| 0–2 | Environment, installation, imports |
| A | Load the FEM reference |
| B | Hyperparameters |
| C | Coefficient, forcing, two-network initialisation, context |
| D | Colourings (row colouring acts on the three scalar rows per point) |
| E | Gramian assembly and the direct solver |
| F | Training — Gauss–Newton, live |
| G–I | Table, convergence figure, solution and flux versus the reference |

## Running them

**Colab.** Open the notebook, set a **GPU runtime** (Runtime → Change runtime
type → A100 or L4), run from the top. The install cell pins NumPy/SciPy to
Colab's loaded versions, so no restart is needed; do not import JAX before it.

**Locally.** Skip the install cell and `pip install -e ".[notebooks]"` instead.

**Reference data** for notebooks 3 and 4: see [`../data/README.md`](../data/README.md).
Set `REFERENCE_ROOT` in Part A, or `$FBPINN_REFERENCE_DIR`, or mount Drive.

## Defaults and runtime

Each notebook is **one configuration**: `DELTA = 2.0`, one `SEED`, no ablation
sweep. Notebook 2 is the exception — it loops over `PRECONDITIONERS`, since
comparing them is its subject; set `PRECONDITIONERS = ("king",)` for a single
run there too.

| Notebook | Problem size | Budget |
|---|---|---|
| 1, 2 | 64×64 subdomains, P = 200,704, N_Ω = 409,600 | 200 GN iterations |
| 3, 4 | 40×40 subdomains, P = 260,800, N_Ω = 480,000 | 100 GN iterations |

To try one quickly, shrink the hyperparameter cell: `N_FREQ = 4`,
`GN_ITERATIONS = 20` (or `K_DOM = 10`, `QUADRATURE_CELL_STRIDE = 8` for
notebooks 3 and 4).

To sweep overlaps or seeds yourself, wrap Parts B–E in a loop over `DELTA` or
`SEED` — everything downstream keys off those two names.

## Committing notebooks

Strip execution output before committing, so the repository stays small and
diffs stay readable:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
