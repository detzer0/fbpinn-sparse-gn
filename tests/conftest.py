"""Shared fixtures: one small FBPINN that every test can afford to build."""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (must follow the x64 switch)

from fbpinn_sparse_gn.decomposition import (  # noqa: E402
    RectangularDecomposition,
    build_decomposition,
)
from fbpinn_sparse_gn.networks import FCN  # noqa: E402
from fbpinn_sparse_gn.problems import poisson  # noqa: E402
from fbpinn_sparse_gn.sparse_ad import compute_colorings  # noqa: E402

N_FREQ = 2
K_DOM = 4
LAYER_SIZES = [2, 5, 1]
OVERLAP_RATIO = 1.6
POINTS_PER_SUBDOMAIN = 40


@pytest.fixture(scope="session")
def geometry():
    """Decomposition metadata and the zonal collocation cloud."""
    n_dom = np.asarray([K_DOM, K_DOM], dtype=np.int32)
    m = int(np.prod(n_dom))
    N_pts = m * POINTS_PER_SUBDOMAIN

    subdomain_xs, subdomain_ws, ps, static_params = build_decomposition(
        n_dom, OVERLAP_RATIO, dim=2
    )

    X, takes, zone_mult = RectangularDecomposition.sample_global_points_by_zone_type(
        n_dom=n_dom,
        subdomain_xs=subdomain_xs,
        subdomain_ws=subdomain_ws,
        N_pts=N_pts,
        seed=0,
        ensure_one_per_zone=True,
    )

    return {
        "n_dom": n_dom,
        "m": m,
        "N_pts": N_pts,
        "subdomain_xs": subdomain_xs,
        "subdomain_ws": subdomain_ws,
        "ps": ps,
        "static_params": static_params,
        "X": X,
        "takes_np": np.asarray(takes, dtype=np.int32),
        "zone_mult": zone_mult,
    }


@pytest.fixture(scope="session")
def context(geometry):
    """A fully built multiscale-Poisson context."""
    params = FCN.init_params(LAYER_SIZES, geometry["m"], jax.random.PRNGKey(0))
    problem = poisson.make_frequency_problem(N_FREQ)

    ctx = poisson.build_context(
        OVERLAP_RATIO,
        problem=problem,
        n_dom=geometry["n_dom"],
        params_template=params,
        network=FCN,
        activation=jnp.tanh,
        layer_sizes=LAYER_SIZES,
        N_pts=geometry["N_pts"],
        collocation_seed=0,
        ensure_one_point_per_zone=True,
        n_test_fine=32,
        verbose=False,
    )
    ctx["params"] = params
    ctx["m"] = geometry["m"]
    ctx["n_dom"] = geometry["n_dom"]
    ctx["colorings"] = compute_colorings(
        ctx["cloud"]["takes_np"],
        geometry["n_dom"],
        ctx["block_size"],
        OVERLAP_RATIO,
        "auto",
    )

    return ctx


@pytest.fixture(scope="session")
def dense_jacobian(context):
    """Dense Jacobian and residual of the scaled residual, as ground truth."""
    theta = context["ravel"](context["params"])

    def scaled_residual(flat):
        return context["residual_unscaled_flat"](flat) * context["residual_scale"]

    return {
        "theta": theta,
        "J": np.asarray(jax.jacfwd(scaled_residual)(theta)),
        "r": np.asarray(scaled_residual(theta)),
    }
