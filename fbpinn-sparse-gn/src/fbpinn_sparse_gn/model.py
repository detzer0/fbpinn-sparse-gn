"""FBPINN evaluation at one collocation point.

The FBPINN ansatz is the normalised partition-of-unity combination of the local
networks that are active at ``x``,

    ``u_theta(x) = sum_{alpha in T_x} w_alpha(x) N_alpha(theta_alpha, n_alpha(x))
                   / sum_{alpha in T_x} w_alpha(x)``,

and a hard-constraint factor ``l(x)`` is multiplied on top so that the Dirichlet
condition holds exactly and the training problem contains only the interior PDE
residual.

Only the *active* subdomains of ``x`` are gathered, which is exactly why the
Jacobian is block-sparse: ``u_theta(x)`` depends on ``theta_alpha`` only for
``alpha`` in the active set ``T_x``.  Padded slots (``takes == -1``) are
gathered from block 0 and then masked out, which keeps the shapes static for
``jit`` and contributes nothing to value or derivative.

This evaluation was previously copied into every ablation notebook (as
``FBPINN`` for the scalar Poisson model and ``fbpinn_branch`` for the mixed
model); both are the same function and live here now.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import vmap

__all__ = ["model_fns_from", "fbpinn_branch", "fbpinn_scalar"]


def model_fns_from(decomposition, network, activation):
    """Bundle the four callables an FBPINN evaluation needs.

    Inputs
    ------
    decomposition : RectangularDecomposition
        Supplies ``norm_fn``, ``unnorm_fn`` and ``window_fn``.
    network : FCN
        Supplies ``network_fn``.
    activation : callable
        Hidden-layer activation.

    Outputs
    -------
    tuple
        ``(norm_fn, network_fn, unnorm_fn, window_fn)``.
    """
    return (
        decomposition.norm_fn,
        network.network_fn(activation),
        decomposition.unnorm_fn,
        decomposition.window_fn,
    )


def _branch_inner(
    branch_params,
    branch_static,
    x,
    norm_fn,
    network_fn,
    unnorm_fn,
    window_fn,
):
    """Windowed contribution of a single subdomain at a single point."""
    x_norm = norm_fn(branch_static, x)
    raw = network_fn(branch_params, x_norm)
    value = unnorm_fn(branch_static, raw)
    window = window_fn(branch_static, x)

    return value * window, window


def fbpinn_branch(
    branch_params,
    static_params,
    x,
    takes,
    model_fns,
    *,
    denominator_floor=None,
):
    """Evaluate one FBPINN output branch at one point.

    Inputs
    ------
    branch_params : pytree
        Local network parameters, leaves of leading dimension ``K``.
    static_params : (K, 2*d) array
        Concatenated ``[xmin, xmax]`` support bounds.
    x : (d,) array
        The evaluation point.
    takes : (kmax,) int array
        Active subdomain ids of ``x``, padded with ``-1``.
    model_fns : tuple
        ``(norm_fn, network_fn, unnorm_fn, window_fn)``, see
        :func:`model_fns_from`.
    denominator_floor : float or None, optional
        Lower clamp on the partition-of-unity denominator.  ``None`` divides by
        the raw window sum (the multiscale Poisson setting); a small positive
        value such as ``1e-14`` guards points that sit numerically on a support
        boundary (the mixed-elliptic setting).

    Outputs
    -------
    array
        The branch output, of the local network's output shape.
    """
    norm_fn, network_fn, unnorm_fn, window_fn = model_fns

    # Padded slots index block 0 and are removed by the mask below.
    safe_takes = jnp.where(takes >= 0, takes, 0)
    params_take = jax.tree_util.tree_map(
        lambda leaf: leaf[safe_takes], branch_params
    )
    static_take = jax.tree_util.tree_map(
        lambda leaf: leaf[safe_takes], static_params
    )

    values, windows = vmap(
        _branch_inner,
        in_axes=(0, 0, None, None, None, None, None),
    )(
        params_take,
        static_take,
        x,
        norm_fn,
        network_fn,
        unnorm_fn,
        window_fn,
    )

    # Normalised partition of unity over the active subdomains only.
    mask = (takes >= 0).reshape((-1, 1))
    numerator = jnp.sum(values * mask, axis=0)
    denominator = jnp.sum(windows * mask, axis=0)

    if denominator_floor is not None:
        denominator = jnp.maximum(denominator, denominator_floor)

    return numerator / denominator


def fbpinn_scalar(
    branch_params,
    static_params,
    x,
    takes,
    model_fns,
    *,
    denominator_floor=None,
):
    """Scalar-valued :func:`fbpinn_branch`, squeezed to a 0-d output."""
    return jnp.squeeze(
        fbpinn_branch(
            branch_params,
            static_params,
            x,
            takes,
            model_fns,
            denominator_floor=denominator_floor,
        )
    )
