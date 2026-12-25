"""Local subdomain networks.

Every subdomain of an FBPINN carries its own small fully connected network.
All ``K`` local networks share one architecture, so their parameters are stored
as a pytree whose leaves all have leading dimension ``K``.  That layout is what
makes the subdomain-major packing of :mod:`fbpinn_sparse_gn.gn_utils` and the
block-sparse Jacobian of :mod:`fbpinn_sparse_gn.sparse_ad` possible: scalar
parameter column ``(alpha, p)`` of the global vector is simply entry ``p`` of
block ``alpha``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import random, vmap

__all__ = ["FCN", "mlp_parameter_count"]


def mlp_parameter_count(sizes):
    """Number of scalar parameters ``n`` of one fully connected network.

    Inputs
    ------
    sizes : sequence[int]
        Layer widths, e.g. ``[2, 12, 1]``.

    Outputs
    -------
    int
        ``sum_l (sizes[l] * sizes[l+1] + sizes[l+1])``, i.e. weights plus biases.
        This is the per-subdomain block size ``n`` of the paper when a single
        network is used, and one summand of it for multi-field models.
    """
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


class FCN:
    """Fully connected network with a vmapped per-subdomain initialiser."""

    @staticmethod
    def _random_layer_params(key, m, n):
        """Draw one dense layer, LeCun-uniform in ``[-1/sqrt(m), 1/sqrt(m)]``."""
        w_key, b_key = random.split(key)

        v = jnp.sqrt(1 / m)
        w = random.uniform(w_key, (n, m), minval=-v, maxval=v)
        b = random.uniform(b_key, (n,), minval=-v, maxval=v)

        return w, b

    @staticmethod
    def _init_params(key, layer_sizes):
        """Parameters of one local network as a list of ``(W, b)`` pairs."""
        keys = random.split(key, len(layer_sizes) - 1)

        return [
            FCN._random_layer_params(k, m, n)
            for k, m, n in zip(keys, layer_sizes[:-1], layer_sizes[1:])
        ]

    @staticmethod
    def init_params(sizes, m, key):
        """Initialise all ``m`` subdomain networks at once.

        Inputs
        ------
        sizes : sequence[int]
            Layer widths of the local network.
        m : int
            Number of subdomains ``K``.
        key : jax.Array
            PRNG key.

        Outputs
        -------
        pytree
            List of ``(W, b)`` pairs whose leaves have shape ``(m, ...)``; the
            leading axis indexes the subdomain.
        """
        key, *subkeys = random.split(key, m + 1)

        # One independent draw per subdomain, stacked along the leading axis.
        ps_u = vmap(FCN._init_params, in_axes=(0,) + (None,))(
            jnp.array(subkeys), sizes
        )

        return ps_u

    @staticmethod
    def network_fn(activation):
        """Return the forward pass of one local network.

        Inputs
        ------
        activation : callable
            Element-wise activation applied after every hidden layer.

        Outputs
        -------
        callable
            ``_model(params, x)`` mapping one point ``x`` to the raw (pre-window,
            pre-constraint) network output.
        """

        def _model(params, x):
            for w, b in params[:-1]:
                outputs = jnp.dot(w, x) + b
                x = activation(outputs)

            final_w, final_b = params[-1]

            return jnp.dot(final_w, x) + final_b

        return _model
