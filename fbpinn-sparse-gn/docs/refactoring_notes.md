# Refactoring notes

What changed when the research code became this repository, and why. Nothing
here changes numerics: the reorganised package was checked stage by stage
against the original sources and agrees **bit for bit** on colourings, Jacobian
recipes, `J_data`, `Jᵀr`, both Gramian storages, the block matvec, every
preconditioner, PCG iterates and the line search.

## Module split

| Was | Is now | Why |
|---|---|---|
| `fbpinn.py` | `decomposition.py` + `networks.py` | geometry and networks are independent concerns; `fbpinn.py` remains as an import shim |
| `utils.py` | `plotting.py` | the file only ever contained figures |
| `RectangularDecomposition.plot` | `plotting.plot_decomposition` | the class method delegates, so existing calls still work |
| (notebook cells) | `sparse_ad.py` | the forward/reverse AD stages were copied verbatim into every notebook |
| (notebook cells) | `model.py` | the FBPINN point evaluation was duplicated as `FBPINN` and `fbpinn_branch` |
| (notebook cells) | `problems/poisson.py`, `problems/mixed_elliptic.py` | PDE definitions and context builders |
| (notebook cells) | `training.py` | timing, record keeping, first-order baseline |
| (notebook cells) | `references.py` | the FEM-reference loader |
| (inside `solvers.py` / `preconditioners.py`) | `krylov.py` | one PCG implementation instead of two |

## Removed duplicates

| Removed | Replacement | Note |
|---|---|---|
| `RectangularDecomposition.pack_params_by_subdomain` | `gn_utils.pack_params_by_subdomain` | identical flat ordering; verified equal |
| `preconditioners._pcg_instrumented` | `krylov.pcg_instrumented` | identical iterates; see below |
| `preconditioners._make_upper_block_gramian_matvec` | `gramian.make_block_gramian_matvec` | the shape check of the private copy was kept |
| `gramian.block_gramian_matvec` (standalone) | `gramian.make_block_gramian_matvec` | the factory caches the off-diagonal index set instead of recomputing the masked transpose product; unused inside the package |
| `compressed_ad._to_host_array`, `gramian._to_host_int64` | `_arrays.to_host_array` | same two-line body |

### The one deliberate behaviour change

The two PCG copies differed only in the **`converged` flag they reported**, not
in the iterates. `solvers.pcg_instrumented` ANDed the flag with an internal
validity guard, which could report `False` on *exact* convergence (where `r·z`
becomes zero and clears the guard in the final update). The private copy in
`preconditioners.py` already noted this and used the residual test alone. The
merged implementation uses the residual test, as its docstring states.

The returned solution vector, iteration count and relative residual are
unchanged in every case.

### Other small fixes

* `solvers.py` referenced `CuDSSSolver` without importing it, so every notebook
  had to monkey-patch it back in:

  ```python
  import fbpinn_sparse_gn.solvers as solver_module
  solver_module.CuDSSSolver = CuDSSSolver      # no longer needed
  ```

  `make_direct_solve_stage` now imports it lazily and raises an install
  message if cuDSS or Spineax is missing. Keeping the import lazy is what lets
  the package import wherever those optional dependencies are absent.

* `README.md` and `pyproject.toml` were empty; the package had no metadata and
  could not be installed with `pip install -e .`.

* Two identical copies of the periodic mixed-elliptic notebook were shipped
  (`... (4).ipynb` and `... (5).ipynb`, byte-identical in their code cells).
  One is kept.

## Import changes

Old notebook imports mostly still work. The two that changed:

```python
# Still fine (via the fbpinn.py shim)
from fbpinn_sparse_gn.fbpinn import FCN, RectangularDecomposition

# Preferred
from fbpinn_sparse_gn import FCN, RectangularDecomposition

# Was defined in the notebook, now importable
from fbpinn_sparse_gn.sparse_ad import (
    compute_colorings, build_sparse_ad_objects,
    make_structured_fwd_sparse_ad_stage, make_structured_rev_sparse_ad_stage,
)

# Moved
from fbpinn_sparse_gn.plotting import plot_loss_and_error   # was utils
from fbpinn_sparse_gn.krylov import pcg_instrumented        # also re-exported
                                                            # from solvers
```

## Documentation conventions

Every module now opens with a docstring saying what it does *and where it sits
in the pipeline*. Public functions document inputs and outputs. Inline `#`
comments mark the mathematical steps — assembling the Gramian in compressed
format, the forward pass, the decompression read-back, the restriction and
prolongation of a Schwarz patch — rather than restating the Python.

Logical groups inside a module are separated by banner comments:

```python
# ======================================================================
# Numerical assemblers
# ======================================================================
```

## Verification

`tests/` reproduces the structural invariants in well under a minute, without
needing cuDSS: the `takes` contract, partition of unity, colouring
orthogonality, both AD modes against a dense Jacobian, both Gramian storages
against a dense Gramian, PCG with every preconditioner, and a
Gauss&ndash;Newton step that descends.

```bash
pytest -q        # 35 passed
```
