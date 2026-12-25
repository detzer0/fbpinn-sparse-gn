"""Spatial differential operators for FBPINN residuals.

The operators here differentiate with respect to the *spatial* coordinate ``x``,
not with respect to the parameters: they build the PDE residual, which the
sparse-AD stage of :mod:`fbpinn_sparse_gn.sparse_ad` then differentiates with
respect to ``theta``.

They are written per point and vmapped by the caller.  Because the FBPINN model
is evaluated only on the active subdomains of that point (``takes``), each
directional derivative costs a few small local forward passes -- no dense
Jacobian, no finite differences and no evaluation of inactive subdomains.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["laplace_2d", "value_and_gradient"]


def laplace_2d(u_model):
    """Lift a scalar model to its two-dimensional Laplacian.

    Uses ``jax.linearize`` of ``grad u`` once per point and then evaluates the
    resulting linear map on the two coordinate directions, so the two second
    derivatives ``d^2u/dx_0^2`` and ``d^2u/dx_1^2`` share one linearisation
    instead of being taken independently.

    Inputs
    ------
    u_model : callable
        ``u_model(fp, x, takes) -> scalar``, with ``fp`` the flat parameter
        vector, ``x`` one point and ``takes`` its active subdomain ids.

    Outputs
    -------
    callable
        ``wrapper(fp, x, takes) -> Laplacian of u at x``.
    """

    def wrapper(fp, x, takes):
        def u_x(x_):
            return u_model(fp, x_, takes)

        e0 = jnp.array([1.0, 0.0], dtype=x.dtype)
        e1 = jnp.array([0.0, 1.0], dtype=x.dtype)

        # Linearise the gradient once; grad_u(e_j) is then the j-th column of
        # the Hessian, of which only the diagonal entry is needed.
        _, grad_u = jax.linearize(jax.grad(u_x), x)

        d2_x0 = grad_u(e0)[0]
        d2_x1 = grad_u(e1)[1]

        return d2_x0 + d2_x1

    return wrapper


def value_and_gradient(scalar_model, dim=2):
    """Lift a scalar model to ``(u(x), grad u(x))`` via forward-mode JVPs.

    One JVP per coordinate direction returns the value together with one
    component of the gradient, which is what the ``H^1`` error diagnostics need.

    Inputs
    ------
    scalar_model : callable
        ``scalar_model(params, x, takes) -> scalar``.
    dim : int, optional
        Spatial dimension.

    Outputs
    -------
    callable
        ``(params, x, takes) -> (value, gradient)`` with ``gradient`` of shape
        ``(dim,)``.
    """

    def wrapper(params, x, takes):
        basis = jnp.eye(dim, dtype=x.dtype)

        single_point = lambda y: scalar_model(params, y, takes)

        value = None
        components = []

        for axis in range(dim):
            value, derivative = jax.jvp(single_point, (x,), (basis[axis],))
            components.append(derivative)

        return value, jnp.stack(components)

    return wrapper
