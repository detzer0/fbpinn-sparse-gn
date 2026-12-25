"""PDE benchmarks of the paper.

Each module here supplies the exact solution or FEM reference, the forcing, the
hard constraint, the residual and the test-grid diagnostics of one benchmark,
and assembles them into a *context*: a dictionary holding everything that
depends on the overlap ratio ``delta``.  Optimiser choice, linear solver and the
training loop stay outside, so the same context serves the Gauss--Newton and the
Adam runs and the direct and the iterative solver.

``poisson``
    Multiscale Poisson problem, manufactured dyadic-frequency solution.
``mixed_elliptic``
    Elliptic problem with rapidly oscillating coefficients in mixed first-order
    (FOSLS) form, validated against a stored FEM reference.
"""

from __future__ import annotations

from . import mixed_elliptic, poisson

__all__ = ["poisson", "mixed_elliptic"]
