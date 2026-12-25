"""Backwards-compatibility shim.

``fbpinn.py`` used to hold both the domain decomposition and the local network.
They now live in :mod:`fbpinn_sparse_gn.decomposition` and
:mod:`fbpinn_sparse_gn.networks`.  This module re-exports them so that

    ``from fbpinn_sparse_gn.fbpinn import FCN, RectangularDecomposition``

keeps working in existing notebooks.  New code should import from the new
modules, or from the package root.

Note that ``RectangularDecomposition.pack_params_by_subdomain`` has been
removed: it duplicated
:func:`fbpinn_sparse_gn.gn_utils.pack_params_by_subdomain`, which produces the
identical flat ordering and is the single implementation now.
"""

from __future__ import annotations

from .decomposition import Cycle, RectangularDecomposition
from .networks import FCN

__all__ = ["Cycle", "RectangularDecomposition", "FCN"]
