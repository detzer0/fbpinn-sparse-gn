# Reference data

The mixed-elliptic benchmarks are validated against stored P1 finite-element
reference solutions. They total about **370 MB**, so they are deliberately
**not** tracked in the git tree — `data/reference/` is in `.gitignore`.

```
data/reference/
├── isotropic/      periodic coefficient   K_per = 3 + cos(2πx₁/ε)cos(2πx₂/ε)   (~155 MB)
└── anisotropic/    diagonal coefficient   K_diag = 1/(2 + 1.6 sin(2π(x₁−x₂)/ε)) (~219 MB)
```

The directory names are historical; the loader accepts both the directory names
and the names used in the paper:

| Paper | `load_fem_reference(...)` | Directory |
|---|---|---|
| periodic coefficient | `"periodic"` or `"isotropic"` | `isotropic/` |
| diagonally oscillating | `"diagonal"` or `"anisotropic"` | `anisotropic/` |

## Getting the data

The loader searches, in order:

1. an explicit `root=` argument;
2. `$FBPINN_REFERENCE_DIR`;
3. `./data/reference`;
4. `/content/drive/MyDrive/sparse_elliptic` (mounted Google Drive in Colab);
5. `/content/sparse_elliptic` (downloaded into a Colab session).

so the same notebook cell works everywhere without edits:

```python
from fbpinn_sparse_gn import load_fem_reference

reference = load_fem_reference("periodic")
print(reference.summary())
```

### Option A — Google Drive (what the ablations used)

Put the two directories under `MyDrive/sparse_elliptic/` and mount Drive in
Colab. Nothing else to configure.

```python
from google.colab import drive
drive.mount("/content/drive")
```

### Option B — a GitHub release asset

Attach the archives to a release and fetch them with the helper:

```bash
python scripts/download_reference_data.py --benchmark periodic
python scripts/download_reference_data.py --benchmark diagonal
```

Set `--base-url` (or `FBPINN_REFERENCE_URL`) to the release once it exists.
Each benchmark is a separate archive so that a user who only needs one does not
download both. Individual files stay under GitHub's 100 MB hard limit, but note
that release assets, not the repository tree, are the right home for them.

### Option C — Zenodo or another archive

Recommended for the published version: a DOI makes the reference data citable
and keeps the repository small. Point `--base-url` at the record.

### Option D — regenerate them

The FEM notebooks that produced these arrays are not part of this repository.
The reference used in the paper is `u_h` at `h = 1/640`, validated by a
mesh-refinement study against `h = 1/812`.

## File layout per benchmark

Nodal arrays on the exact P1 triangulation:

| File | Shape | Meaning |
|---|---|---|
| `fem_mesh_fine.npy` | `(N_nodes, 2)` | node coordinates |
| `fem_triangles_fine.npy` | `(N_cells, 3)` | connectivity |
| `u_fem_fine.npy` | `(N_nodes,)` | field `u_h` |
| `du_dx_fem_fine.npy`, `du_dy_fem_fine.npy` | `(N_nodes,)` | gradient components |
| `phi1_fem_fine.npy`, `phi2_fem_fine.npy` | `(N_nodes,)` | flux components |

Quadrature grid, `fem_quadrature.npz` — a six-point Dunavant rule per triangle:

| Key | Shape | Meaning |
|---|---|---|
| `x`, `w` | `(N_q, 2)`, `(N_q,)` | Gauss points and weights (`Σw = 1`) |
| `cell` | `(N_q,)` | owning triangle, used by `quadrature_cell_stride` |
| `kappa` | `(N_q,)` | coefficient at the Gauss points |
| `u`, `grad`, `flux` | `(N_q,)`, `(N_q, 2)`, `(N_q, 2)` | cell problem 1 (drift `e₁`) |
| `u2`, `grad2`, `flux2` | same | cell problem 2 (drift `e₂`) |
| `quad_bary`, `quad_weights` | `(6, 3)`, `(6,)` | the reference rule |
| `params` | scalar string | the FEM parameters, checked against the notebook |

Nodal arrays exist for **cell problem 1 only**, so the field figures require
`cell_problem=1`; the quadrature error norms work for both.

Some benchmarks additionally ship `fem_reference.npz`, `cell_area_fem_fine.npy`,
`cell_midpoints_fem_fine.npy` and `grad_cells_fem_fine.npy`. These are not
needed by the notebooks and can be omitted from a release archive.

## Why errors are computed on the quadrature grid

`E_L2` and `E_H1` are integrals against the same rule the FEM solution was
assembled with, not nodal averages, so they are honest ratios of integrals.
Sub-sampling with `quadrature_cell_stride` keeps that property: every
`stride`-th triangle contributes **all** of its Gauss points, so the sub-sampled
rule is still a quadrature rule on a subset of cells.

## Stokes benchmark

The Stokes-flow reference solutions are maintained separately by a co-author and
are not part of this repository yet.
