"""Block-sparse Gauss--Newton optimization of FBPINNs.

Reference implementation for the preprint *Block-sparse Gauss--Newton
optimization of finite basis physics-informed neural networks*.

Pipeline of one Gauss--Newton iteration
---------------------------------------
Each iteration solves the damped normal equations

    ``(J_R^T J_R + mu I) s_k = J_R^T R``,   ``theta_{k+1} = theta_k - eta_k s_k``

in five stages, each of which is a module here::

    takes            decomposition.py   active sets from zonal sampling
      |
      +-- colouring  coloring.py        block colours (fwd) / row colours (rev)
      |
    sparse AD        sparse_ad.py       compressed Jacobian -> J_data
      |              compressed_ad.py   decompression + J^T r
      |
    Gramian          gramian.py         block J^T J, CSR or dense block pairs
      |
    linear solve     solvers.py         cuDSS direct, or PCG + preconditioners.py
      |
    line search      gn_utils.py        step size eta_k

The structural object everything derives from is ``takes``, the padded array of
active subdomains per residual row: it fixes the Jacobian sparsity, both
colourings and the Gramian block pattern, and it never changes during training.

Module map
----------
``decomposition``   overlapping partition, windows, zonal sampling, active sets
``networks``        local subdomain networks
``model``           FBPINN evaluation at one point
``derivatives``     spatial differential operators for the residual
``coloring``        structurally orthogonal row and column colourings
``sparse_ad``       forward/reverse compressed Jacobian stages
``compressed_ad``   decompression recipes and ``J^T r`` assembly
``gramian``         block-sparse ``J^T J`` assembly
``krylov``          preconditioned conjugate gradients
``preconditioners`` block Jacobi and additive Schwarz patches
``solvers``         direct and iterative linear-solve stages
``gn_utils``        parameter packing and line search
``training``        timing, bookkeeping and the Adam baseline
``problems``        the PDE benchmarks
``references``      stored FEM reference loader
``plotting``        figures
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import (
    coloring,
    compressed_ad,
    decomposition,
    derivatives,
    gn_utils,
    gramian,
    krylov,
    model,
    networks,
    plotting,
    preconditioners,
    problems,
    references,
    solvers,
    sparse_ad,
    training,
)
from .coloring import color_sp_column, color_sp_row
from .compressed_ad import (
    make_jtr_assembler_from_jdata,
    prepare_compressed_ad_recipe,
)
from .decomposition import RectangularDecomposition, build_decomposition
from .gn_utils import make_line_search_update, pack_params_by_subdomain
from .gramian import (
    make_block_gramian_blocks_assembler,
    make_block_gramian_matvec,
    make_damped_block_jtj_assembler,
    prepare_block_gramian_recipe,
    prepare_block_jtj_recipe,
)
from .networks import FCN, mlp_parameter_count
from .references import load_fem_reference
from .solvers import make_direct_solve_stage, make_iterative_solve_stage
from .sparse_ad import build_sparse_ad_objects, compute_colorings

__all__ = [
    "__version__",
    # Modules
    "coloring",
    "compressed_ad",
    "decomposition",
    "derivatives",
    "gn_utils",
    "gramian",
    "krylov",
    "model",
    "networks",
    "plotting",
    "preconditioners",
    "problems",
    "references",
    "solvers",
    "sparse_ad",
    "training",
    # Geometry and model
    "RectangularDecomposition",
    "build_decomposition",
    "FCN",
    "mlp_parameter_count",
    # Colouring and sparse AD
    "color_sp_column",
    "color_sp_row",
    "compute_colorings",
    "build_sparse_ad_objects",
    "prepare_compressed_ad_recipe",
    "make_jtr_assembler_from_jdata",
    # Gramian
    "prepare_block_jtj_recipe",
    "prepare_block_gramian_recipe",
    "make_damped_block_jtj_assembler",
    "make_block_gramian_blocks_assembler",
    "make_block_gramian_matvec",
    # Solve and step
    "make_direct_solve_stage",
    "make_iterative_solve_stage",
    "make_line_search_update",
    "pack_params_by_subdomain",
    # Data
    "load_fem_reference",
]
