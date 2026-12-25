"""Loader for the stored P1 FEM references of the mixed elliptic benchmarks.

The reference solutions total a few hundred megabytes, so they are **not**
tracked in the git tree (see ``data/README.md``).  This module resolves them
from whichever location is available, in order:

1. an explicit ``root=`` argument;
2. the ``FBPINN_REFERENCE_DIR`` environment variable;
3. ``./data/reference`` relative to the repository root;
4. ``/content/drive/MyDrive/sparse_elliptic`` (mounted Google Drive in Colab);
5. ``/content/sparse_elliptic`` (downloaded into a Colab session).

so the same notebook cell works on a workstation, from Drive, or from a release
download without edits.

Each benchmark directory holds

``fem_mesh_fine.npy``, ``fem_triangles_fine.npy``
    P1 triangulation of the reference solution.
``u_fem_fine.npy``, ``du_dx_fem_fine.npy``, ``du_dy_fem_fine.npy``
    Nodal field and its derivatives.
``phi1_fem_fine.npy``, ``phi2_fem_fine.npy``
    Nodal flux components.
``fem_quadrature.npz``
    Six-point Dunavant rule per triangle: points ``x``, weights ``w``, cell ids
    ``cell``, coefficient ``kappa``, and the exact P1 fields ``u``, ``grad``,
    ``flux`` of cell problem 1 (``u2``, ``grad2``, ``flux2`` for cell problem 2).

Error norms are integrated on the **quadrature grid**, against the same rule the
FEM solution was assembled with, rather than being nodal averages.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["FEMReference", "default_reference_root", "load_fem_reference"]


# Directory name per benchmark.  "isotropic" is the historical name of the
# periodic (square-lattice) coefficient directory; both spellings are accepted.
_BENCHMARK_DIRS = {
    "periodic": "isotropic",
    "isotropic": "isotropic",
    "diagonal": "anisotropic",
    "anisotropic": "anisotropic",
}

_NODE_ARRAYS = (
    "fem_mesh_fine",
    "u_fem_fine",
    "du_dx_fem_fine",
    "du_dy_fem_fine",
    "phi1_fem_fine",
    "phi2_fem_fine",
    "fem_triangles_fine",
)

_CANDIDATE_ROOTS = (
    Path("data/reference"),
    Path("../data/reference"),
    Path("/content/drive/MyDrive/sparse_elliptic"),
    Path("/content/sparse_elliptic"),
)


@dataclass
class FEMReference:
    """One loaded FEM reference solution.

    Attributes
    ----------
    benchmark : str
        ``"periodic"`` or ``"diagonal"``.
    root : Path
        Directory the arrays were read from.
    mesh_xy : (N_nodes, 2) ndarray
        Node coordinates.
    triangles : (N_cells, 3) int ndarray
        P1 connectivity, the exact FEM triangulation.
    u, grad, flux : ndarray
        Nodal field, gradient ``(N_nodes, 2)`` and flux ``(N_nodes, 2)``.
    boundary_mask, interior_mask : (N_nodes,) bool ndarray
        Node classification on ``dOmega``.
    quadrature : dict
        ``x``, ``w``, ``cell``, ``kappa``, ``u``, ``grad``, ``flux`` and the
        integrals ``reference_norms``.
    params : dict
        Parameters the FEM notebook recorded, used for consistency checks.
    """

    benchmark: str
    root: Path
    mesh_xy: np.ndarray
    triangles: np.ndarray
    u: np.ndarray
    grad: np.ndarray
    flux: np.ndarray
    boundary_mask: np.ndarray
    interior_mask: np.ndarray
    quadrature: dict
    params: dict = field(default_factory=dict)

    @property
    def n_nodes(self):
        return int(self.mesh_xy.shape[0])

    @property
    def n_cells(self):
        return int(self.triangles.shape[0])

    @property
    def typical_element_size(self):
        """``h ~ sqrt(2 |Omega| / N_cells)`` for a right-triangle mesh."""
        return float(np.sqrt(2.0 / self.n_cells))

    def triangulation(self):
        """A ``matplotlib.tri.Triangulation`` on the exact FEM mesh.

        Built from the stored connectivity, not from a Delaunay
        re-triangulation of the nodes, so the plotted fields are the FEM
        fields.
        """
        import matplotlib.tri as mtri

        return mtri.Triangulation(
            self.mesh_xy[:, 0], self.mesh_xy[:, 1], self.triangles
        )

    def summary(self):
        """One-line-per-item description, for a notebook cell."""
        norms = self.quadrature["reference_norms"]

        return "\n".join(
            [
                f"benchmark                 : {self.benchmark}",
                f"reference directory       : {self.root}",
                f"reference nodes           : {self.n_nodes:,}",
                f"reference triangles       : {self.n_cells:,}",
                f"typical element size h    : {self.typical_element_size:.5f}",
                f"quadrature points         : "
                f"{self.quadrature['x'].shape[0]:,}",
                f"sum of quadrature weights : "
                f"{float(self.quadrature['w'].sum()):.12f}",
                f"||u||_L2  (quadrature)    : {np.sqrt(norms['l2']):.6e}",
                f"|u|_H1    (quadrature)    : "
                f"{np.sqrt(norms['h1_seminorm']):.6e}",
                f"||phi||_L2 (quadrature)   : {np.sqrt(norms['flux']):.6e}",
                f"FEM parameters            : {json.dumps(self.params)}",
            ]
        )


def default_reference_root():
    """First existing reference root, or ``None``.

    Checks ``FBPINN_REFERENCE_DIR`` and then the standard locations listed in
    the module docstring.
    """
    env_root = os.environ.get("FBPINN_REFERENCE_DIR")

    if env_root:
        return Path(env_root)

    for candidate in _CANDIDATE_ROOTS:
        if candidate.exists():
            return candidate

    return None


def load_fem_reference(
    benchmark,
    *,
    root=None,
    cell_problem=1,
    load_nodes=True,
):
    """Load one stored FEM reference.

    Inputs
    ------
    benchmark : {"periodic", "diagonal"}
        Which coefficient field.  ``"isotropic"`` and ``"anisotropic"`` are
        accepted as aliases of the on-disk directory names.
    root : path-like, optional
        Directory containing the benchmark subdirectories.  Resolved by
        :func:`default_reference_root` when omitted.
    cell_problem : {1, 2}, optional
        Drift direction ``e_1`` or ``e_2``.  Both have quadrature data; nodal
        arrays are stored for cell problem 1 only, so the field figures need
        ``cell_problem=1``.
    load_nodes : bool, optional
        Skip the nodal arrays when only error norms are needed.

    Outputs
    -------
    FEMReference
    """
    benchmark = str(benchmark).strip().lower()

    if benchmark not in _BENCHMARK_DIRS:
        raise ValueError(
            f"benchmark must be one of {sorted(set(_BENCHMARK_DIRS))}; "
            f"got {benchmark!r}."
        )

    cell_problem = int(cell_problem)

    if cell_problem not in (1, 2):
        raise ValueError("cell_problem must be 1 or 2.")

    root = Path(root) if root is not None else default_reference_root()

    if root is None:
        raise FileNotFoundError(
            "No FEM reference directory found. Set FBPINN_REFERENCE_DIR, pass "
            "root=..., or run scripts/download_reference_data.py. "
            "See data/README.md."
        )

    directory = Path(root) / _BENCHMARK_DIRS[benchmark]

    if not directory.exists():
        raise FileNotFoundError(
            f"{directory} does not exist. Expected subdirectories "
            f"{sorted(set(_BENCHMARK_DIRS.values()))} under {root}."
        )

    canonical = "periodic" if _BENCHMARK_DIRS[benchmark] == "isotropic" else "diagonal"

    # ------------------------------------------------------------------
    # Nodal arrays on the exact P1 triangulation
    # ------------------------------------------------------------------

    def _load(name, dtype=np.float64):
        path = directory / f"{name}.npy"

        if not path.exists():
            raise FileNotFoundError(path)

        return np.asarray(np.load(path), dtype=dtype)

    if load_nodes:
        arrays = {name: _load(name) for name in _NODE_ARRAYS[:-1]}
        triangles = _load("fem_triangles_fine", np.int64).astype(np.int32)

        mesh_xy = arrays["fem_mesh_fine"]
        u = arrays["u_fem_fine"].reshape(-1)
        grad = np.stack(
            [
                arrays["du_dx_fem_fine"].reshape(-1),
                arrays["du_dy_fem_fine"].reshape(-1),
            ],
            axis=1,
        )
        flux = np.stack(
            [
                arrays["phi1_fem_fine"].reshape(-1),
                arrays["phi2_fem_fine"].reshape(-1),
            ],
            axis=1,
        )

        n_nodes = mesh_xy.shape[0]

        if mesh_xy.ndim != 2 or mesh_xy.shape[1] != 2:
            raise ValueError(
                f"fem_mesh_fine must have shape (N, 2); got {mesh_xy.shape}."
            )
        for name, array in (("u", u), ("grad", grad), ("flux", flux)):
            if array.shape[0] != n_nodes or not np.all(np.isfinite(array)):
                raise ValueError(f"Nodal array {name!r} is malformed.")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("fem_triangles_fine must have shape (n_cells, 3).")
        if triangles.max() >= n_nodes or triangles.min() < 0:
            raise ValueError("fem_triangles_fine indexes nodes outside the mesh.")
        if np.min(mesh_xy) < -1.0e-12 or np.max(mesh_xy) > 1.0 + 1.0e-12:
            raise ValueError("The reference mesh is not contained in [0,1]^2.")

        boundary_mask = (
            np.isclose(mesh_xy[:, 0], 0.0)
            | np.isclose(mesh_xy[:, 0], 1.0)
            | np.isclose(mesh_xy[:, 1], 0.0)
            | np.isclose(mesh_xy[:, 1], 1.0)
        )
    else:
        mesh_xy = triangles = u = grad = flux = boundary_mask = None

    # ------------------------------------------------------------------
    # Quadrature grid (where every error norm is integrated)
    # ------------------------------------------------------------------

    quadrature_path = directory / "fem_quadrature.npz"

    if not quadrature_path.exists():
        raise FileNotFoundError(
            f"{quadrature_path} is missing. Re-run the FEM notebook so that "
            "the quadrature grid (points, weights, u, grad, flux) is saved."
        )

    with np.load(quadrature_path, allow_pickle=False) as quadrature_file:
        keys = {1: ("u", "grad", "flux"), 2: ("u2", "grad2", "flux2")}[
            cell_problem
        ]

        for key in keys:
            if key not in quadrature_file:
                raise KeyError(
                    f"fem_quadrature.npz has no array {key!r}. Re-run the FEM "
                    "notebook so that both cell problems are saved."
                )

        quadrature = {
            "x": np.asarray(quadrature_file["x"], dtype=np.float64),
            "w": np.asarray(quadrature_file["w"], dtype=np.float64),
            "cell": np.asarray(quadrature_file["cell"], dtype=np.int64).reshape(-1),
            "kappa": np.asarray(
                quadrature_file["kappa"], dtype=np.float64
            ).reshape(-1),
            "u": np.asarray(quadrature_file[keys[0]], dtype=np.float64).reshape(-1),
            "grad": np.asarray(quadrature_file[keys[1]], dtype=np.float64),
            "flux": np.asarray(quadrature_file[keys[2]], dtype=np.float64),
            "points_per_cell": int(
                np.asarray(quadrature_file["quad_weights"]).size
            ),
        }
        params = json.loads(str(quadrature_file["params"]))

        if mesh_xy is None:
            mesh_xy = np.asarray(quadrature_file["mesh_xy"], dtype=np.float64)
            triangles = np.asarray(quadrature_file["triangles"], dtype=np.int32)

    n_quadrature = quadrature["x"].shape[0]

    if quadrature["w"].shape != (n_quadrature,):
        raise ValueError("Quadrature weights and points are not aligned.")
    if (
        quadrature["grad"].shape != (n_quadrature, 2)
        or quadrature["flux"].shape != (n_quadrature, 2)
    ):
        raise ValueError("Quadrature gradient/flux arrays must have shape (Nq, 2).")

    # The weights must integrate |Omega| = 1 exactly.
    area = float(quadrature["w"].sum())

    if not np.isclose(area, 1.0, rtol=0.0, atol=1.0e-8):
        raise ValueError(
            f"Quadrature weights sum to {area:.12f}, expected |Omega| = 1."
        )
    if np.any(quadrature["w"] <= 0.0):
        raise ValueError("Quadrature weights must be strictly positive.")
    if np.min(quadrature["x"]) < 0.0 or np.max(quadrature["x"]) > 1.0:
        raise ValueError("Quadrature points leave the unit square.")

    # Constant denominators of the relative errors, computed once on the host.
    reference_norms = {
        "l2": float(np.sum(quadrature["w"] * quadrature["u"] ** 2)),
        "h1_seminorm": float(
            np.sum(quadrature["w"] * np.sum(quadrature["grad"] ** 2, axis=1))
        ),
        "flux": float(
            np.sum(quadrature["w"] * np.sum(quadrature["flux"] ** 2, axis=1))
        ),
    }
    reference_norms["h1"] = (
        reference_norms["l2"] + reference_norms["h1_seminorm"]
    )
    quadrature["reference_norms"] = reference_norms

    if boundary_mask is None:
        boundary_mask = (
            np.isclose(mesh_xy[:, 0], 0.0)
            | np.isclose(mesh_xy[:, 0], 1.0)
            | np.isclose(mesh_xy[:, 1], 0.0)
            | np.isclose(mesh_xy[:, 1], 1.0)
        )

    return FEMReference(
        benchmark=canonical,
        root=directory,
        mesh_xy=mesh_xy,
        triangles=triangles,
        u=u,
        grad=grad,
        flux=flux,
        boundary_mask=boundary_mask,
        interior_mask=~boundary_mask,
        quadrature=quadrature,
        params=params,
    )
