"""Multiscale Poisson benchmark.

    ``-Lap u = f``  in ``Omega = (0,1)^2``,   ``u = 0`` on ``dOmega``,

with the manufactured dyadic-frequency solution and forcing

    ``u*(x)  = (1/N_f) sum_{j=1..N_f} sin(pi w_j x_1) sin(pi w_j x_2)``,
    ``f(x)   = (1/N_f) sum_{j=1..N_f} 2 (pi w_j)^2 sin(pi w_j x_1) sin(pi w_j x_2)``,
    ``w_j    = 2^j``.

The Dirichlet condition is imposed exactly by multiplying the FBPINN ansatz by

    ``l(x) = prod_l tanh(x_l / sigma_c) tanh((1 - x_l) / sigma_c)``,
    ``sigma_c = 1 / w_max``,

so training involves only the interior residual.  The discrete residual is
quadrature weighted, ``r = (-Lap u_theta - f) / sqrt(N_Omega)``, which makes the
loss ``L = 0.5 ||r||^2`` a mean rather than a sum and keeps it comparable across
collocation budgets.

Test-grid diagnostics
---------------------
The relative errors and the ``L^2`` test loss are evaluated on a uniform grid in
**one** jitted pass.  The FBPINN is evaluated on the flat list of
``(test point, active subdomain)`` pairs with batched ``einsum`` and
``segment_sum`` (no padding), and nested forward-mode JVPs in ``x`` return ``u``
together with ``Lap u``.  Diagnostics never enter the optimisation wall time.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap

from ..decomposition import RectangularDecomposition, build_decomposition
from ..derivatives import laplace_2d
from ..gn_utils import pack_params_by_subdomain
from ..model import fbpinn_scalar, model_fns_from

__all__ = [
    "make_frequency_problem",
    "build_context",
    "make_classical_adam_backend",
]


def make_frequency_problem(n_freq):
    """Exact solution and forcing of the ``N_f``-frequency Poisson problem.

    Inputs
    ------
    n_freq : int
        Number of dyadic frequencies ``N_f``; the leading frequency is
        ``w_max = 2^N_f``.

    Outputs
    -------
    dict
        ``omegas``, ``u_star_vmap`` and ``forcing_vmap`` (both batched over
        points).
    """
    n_freq = int(n_freq)

    if n_freq < 1:
        raise ValueError("n_freq must be a positive integer.")

    omegas = jnp.asarray(2.0 ** np.arange(1, n_freq + 1))

    # -Lap of a sin-sin mode of frequency w is 2 (pi w)^2 times the mode.
    coeffs = 2.0 * (omegas * jnp.pi) ** 2

    def u_star(x):
        return jnp.array(
            [
                jnp.mean(
                    jnp.sin(omegas * jnp.pi * x[0])
                    * jnp.sin(omegas * jnp.pi * x[1])
                )
            ]
        )

    def forcing_function(x):
        return jnp.array(
            [
                jnp.mean(
                    coeffs
                    * jnp.sin(omegas * jnp.pi * x[0])
                    * jnp.sin(omegas * jnp.pi * x[1])
                )
            ]
        )

    return {
        "omegas": omegas,
        "u_star_vmap": jax.vmap(u_star, in_axes=0),
        "forcing_vmap": jax.vmap(forcing_function, in_axes=0),
    }


def build_context(
    overlap_ratio,
    *,
    problem,
    n_dom,
    params_template,
    network,
    activation,
    layer_sizes,
    N_pts,
    collocation_seed=0,
    ensure_one_point_per_zone=True,
    hard_constraint_sigma=None,
    n_test_fine=250,
    decomposition=RectangularDecomposition,
    verbose=True,
):
    """Build every overlap-dependent object of the Poisson benchmark.

    Inputs
    ------
    overlap_ratio : float
        Overlap ratio ``delta``.
    problem : dict
        Output of :func:`make_frequency_problem`.
    n_dom : sequence[int]
        Subdomains per coordinate direction.
    params_template : pytree
        Any initialisation; fixes the pytree structure and the block size.
    network, activation, layer_sizes
        Local network class, activation and layer widths.
    N_pts : int
        Collocation budget ``N_Omega``.
    collocation_seed : int, optional
        Seed of the zonal sampler.
    ensure_one_point_per_zone : bool, optional
        Guarantee at least one point per zone.
    hard_constraint_sigma : float or None, optional
        Width ``sigma_c`` of the boundary layer; ``None`` uses ``1 / w_max``.
    n_test_fine : int, optional
        Side length of the uniform test grid.
    decomposition : class, optional
        Decomposition class.
    verbose : bool, optional
        Print the one-off consistency check of the test diagnostics.

    Outputs
    -------
    dict
        Decomposition metadata, the collocation cloud, the packing callables,
        the residual and loss, and the jitted ``test_diagnostics``.
    """
    overlap_ratio = float(overlap_ratio)
    n_dom = np.asarray(n_dom)
    dim = len(n_dom)
    m = int(np.prod(n_dom))

    subdomain_xs, subdomain_ws, ps, static_params = build_decomposition(
        n_dom, overlap_ratio, dim=dim
    )

    # ------------------------------------------------------------------
    # Zonal collocation cloud
    # ------------------------------------------------------------------

    def sample_cloud(sampling_seed):
        X_np, takes_np, zone_mult, zones, zone_counts = (
            decomposition.sample_global_points_by_zone_type(
                n_dom=n_dom,
                subdomain_xs=subdomain_xs,
                subdomain_ws=subdomain_ws,
                N_pts=N_pts,
                seed=int(sampling_seed),
                ensure_one_per_zone=ensure_one_point_per_zone,
                return_metadata=True,
            )
        )

        X = jnp.asarray(X_np)
        forcing = jnp.ravel(jnp.asarray(problem["forcing_vmap"](X)))

        return {
            "X": X,
            "takes": jnp.asarray(takes_np),
            "takes_np": np.asarray(takes_np, dtype=np.int32),
            "forcing": forcing,
            "zone_mult": zone_mult,
            "n_zones": len(zones),
            "zone_counts": zone_counts,
        }

    cloud = sample_cloud(collocation_seed)

    # ------------------------------------------------------------------
    # Hard-constrained FBPINN and the Poisson residual
    # ------------------------------------------------------------------

    model_fns = model_fns_from(decomposition, network, activation)

    sigma_constraint = (
        1.0 / jnp.max(problem["omegas"])
        if hard_constraint_sigma is None
        else float(hard_constraint_sigma)
    )

    def dist_fct(x):
        """Boundary distance factor l(x); vanishes on dOmega."""
        x1, x2 = x[0], x[1]

        return (
            jnp.tanh(x1 / sigma_constraint)
            * jnp.tanh((1.0 - x1) / sigma_constraint)
            * jnp.tanh(x2 / sigma_constraint)
            * jnp.tanh((1.0 - x2) / sigma_constraint)
        )

    def model(params, x, local_takes):
        return (
            fbpinn_scalar(params, static_params, x, local_takes, model_fns)
            * dist_fct(x)
        )

    flat_template, unravel, ravel, block_size = pack_params_by_subdomain(
        params_template, m
    )

    def u_model(flat_params, x, local_takes):
        return jnp.squeeze(model(unravel(flat_params), x, local_takes))

    u_laplace_model = laplace_2d(u_model)

    # Quadrature weighting M^{-1/2}: makes 0.5||r||^2 a mean over points.
    residual_scale = jnp.asarray(
        1.0 / np.sqrt(N_pts), dtype=cloud["X"].dtype
    )

    def residual_unscaled_data(flat_params, X, takes, forcing):
        lap_u = vmap(u_laplace_model, in_axes=(None, 0, 0))(
            flat_params, X, takes
        )

        return -jnp.ravel(lap_u) - forcing

    def loss_flat_data(flat_params, X, takes, forcing):
        residual = (
            residual_unscaled_data(flat_params, X, takes, forcing)
            * residual_scale
        )

        return 0.5 * jnp.inner(residual, residual)

    X_fixed, takes_fixed, forcing_fixed = (
        cloud["X"],
        cloud["takes"],
        cloud["forcing"],
    )

    def residual_unscaled_flat(flat_params):
        """Fixed-cloud residual consumed by the structured sparse-AD stage."""
        return residual_unscaled_data(
            flat_params, X_fixed, takes_fixed, forcing_fixed
        )

    @jax.jit
    def loss_tree(params):
        return loss_flat_data(
            ravel(params), X_fixed, takes_fixed, forcing_fixed
        )

    # ------------------------------------------------------------------
    # Test-grid diagnostics (never part of the optimisation wall time)
    # ------------------------------------------------------------------

    x_test = jnp.linspace(0.0, 1.0, n_test_fine)
    X1_test, X2_test = jnp.meshgrid(x_test, x_test, indexing="ij")
    X_test_base = jnp.stack([X1_test.ravel(), X2_test.ravel()], axis=1)
    X_test, takes_test = decomposition.get_inputs_tree(X_test_base, ps)

    truth_test = jnp.ravel(problem["u_star_vmap"](X_test))
    truth_l1 = jnp.maximum(
        jnp.mean(jnp.abs(truth_test)), jnp.finfo(truth_test.dtype).tiny
    )
    truth_l2 = jnp.maximum(
        jnp.sqrt(jnp.mean(truth_test**2)), jnp.finfo(truth_test.dtype).tiny
    )

    # Flat (test point, active subdomain) pair list: no padding, so the
    # diagnostic pass is a few batched einsums plus two segment sums.
    takes_test_host = np.asarray(jax.device_get(takes_test))
    test_point_ids, test_slots = np.nonzero(takes_test_host >= 0)
    test_pair_m = jnp.asarray(
        takes_test_host[test_point_ids, test_slots], dtype=jnp.int32
    )
    test_pair_n = jnp.asarray(test_point_ids, dtype=jnp.int32)

    n_test_points = int(X_test.shape[0])
    forcing_test = jnp.ravel(problem["forcing_vmap"](X_test))

    test_centres = jnp.asarray(
        0.5 * (np.asarray(ps[0]) + np.asarray(ps[1])), dtype=X_test.dtype
    )
    test_half_widths = jnp.asarray(
        0.5 * (np.asarray(ps[1]) - np.asarray(ps[0])), dtype=X_test.dtype
    )
    dist_test_vmap = jax.vmap(dist_fct)

    def u_test_pairs(params, X):
        """FBPINN value on the whole test grid, evaluated pair by pair."""
        xn = (
            X[test_pair_n] - test_centres[test_pair_m]
        ) / test_half_widths[test_pair_m]

        h = xn

        for W, b in params[:-1]:
            h = activation(
                jnp.einsum("sij,sj->si", W[test_pair_m], h) + b[test_pair_m]
            )

        W, b = params[-1]
        v = (jnp.einsum("sij,sj->si", W[test_pair_m], h) + b[test_pair_m])[:, 0]

        window = jnp.where(
            jnp.all(jnp.abs(xn) < 1.0, axis=1),
            jnp.prod(((1.0 + jnp.cos(jnp.pi * xn)) / 2.0) ** 2, axis=1),
            0.0,
        )

        # Partition of unity as two segment sums over the pair list.
        numerator = jax.ops.segment_sum(
            v * window, test_pair_n, n_test_points, indices_are_sorted=True
        )
        denominator = jax.ops.segment_sum(
            window, test_pair_n, n_test_points, indices_are_sorted=True
        )

        return numerator / denominator * dist_test_vmap(X)

    def u_and_laplacian_test(params):
        """``u`` and ``Lap u`` on the test grid via nested forward-mode JVPs."""
        u = lambda Y: u_test_pairs(params, Y)

        laplacian = jnp.zeros((n_test_points,), dtype=X_test.dtype)
        u_value = None

        for j in range(X_test.shape[1]):
            direction = jnp.zeros_like(X_test).at[:, j].set(1.0)
            first = lambda Y, d=direction: jax.jvp(u, (Y,), (d,))

            # Nesting two JVPs in the same direction gives the second
            # derivative along that axis, and the value as a by-product.
            (u_value, _), (_, second) = jax.jvp(first, (X_test,), (direction,))
            laplacian = laplacian + second

        return u_value, laplacian

    @jax.jit
    def test_diagnostics(params):
        """Relative ``L^1``/``L^2`` errors and the ``L^2`` test loss."""
        u_value, laplacian = u_and_laplacian_test(params)

        difference = u_value - truth_test
        residual = -laplacian - forcing_test

        return (
            jnp.mean(jnp.abs(difference)) / truth_l1,
            jnp.sqrt(jnp.mean(difference**2)) / truth_l2,
            0.5 * jnp.mean(residual * residual),
        )

    # One-off check of the pair-list evaluation against the per-point model.
    n_check = min(2048, n_test_points)
    u_check, lap_check = jax.jit(u_and_laplacian_test)(params_template)

    u_reference = jnp.ravel(
        jax.vmap(lambda x, t: model(params_template, x, t))(
            X_test[:n_check], takes_test[:n_check]
        )
    )
    lap_reference = jnp.ravel(
        jax.vmap(u_laplace_model, in_axes=(None, 0, 0))(
            ravel(params_template), X_test[:n_check], takes_test[:n_check]
        )
    )

    u_gap = float(jnp.max(jnp.abs(u_check[:n_check] - u_reference))) / max(
        float(jnp.max(jnp.abs(u_reference))), 1e-300
    )
    lap_gap = float(jnp.max(jnp.abs(lap_check[:n_check] - lap_reference))) / max(
        float(jnp.max(jnp.abs(lap_reference))), 1e-300
    )

    if verbose:
        print(
            f"[delta={overlap_ratio:g}] test-diagnostics check: "
            f"max rel. diff u {u_gap:.1e}, Lap u {lap_gap:.1e}"
        )

    if max(u_gap, lap_gap) > (1e-8 if jax.config.jax_enable_x64 else 1e-4):
        warnings.warn(
            "Pair-list test diagnostics differ from the per-point model "
            f"(u {u_gap:.1e}, Lap u {lap_gap:.1e})."
        )

    del u_check, lap_check, u_reference, lap_reference

    return {
        "overlap_ratio": overlap_ratio,
        "ps": ps,
        "static_params": static_params,
        "sigma_constraint": float(sigma_constraint),
        "sample_cloud": sample_cloud,
        "cloud": cloud,
        "unravel": unravel,
        "ravel": ravel,
        "block_size": int(block_size),
        "n_total": int(flat_template.size),
        "residual_scale": residual_scale,
        "residual_unscaled_flat": residual_unscaled_flat,
        "loss_flat_data": loss_flat_data,
        "loss_tree": loss_tree,
        "model": model,
        "dist_fct": dist_fct,
        "test_diagnostics": test_diagnostics,
        "X_test": X_test,
        "takes_test": takes_test,
        "truth_test": truth_test,
        "u_and_laplacian_test": u_and_laplacian_test,
    }


# ======================================================================
# Adam baseline (classical PINN gradient)
# ======================================================================


def make_classical_adam_backend(
    context,
    *,
    params_template,
    m,
    activation,
    dtype="float32",
):
    """Standard-PINN loss and gradient, for the Adam comparison.

    This is deliberately *not* the Gauss--Newton pipeline: the FBPINN is
    evaluated on the flat list of ``(point, active subdomain)`` pairs with
    batched ``einsum`` and ``segment_sum``, the Laplacian comes from nested
    forward-mode JVPs in ``x``, and the gradient from a single
    ``jax.value_and_grad``.  No colouring and no padding -- exactly how a
    first-order PINN code would compute it, so the comparison is fair.

    Inputs
    ------
    context : dict
        Output of :func:`build_context`.
    params_template : pytree
        Fixes the pytree structure for the dtype-preserving unravel.
    m : int
        Number of subdomains ``K``.
    activation : callable
        Hidden-layer activation.
    dtype : str, optional
        ``"float32"`` (the usual choice for first-order PINN training, and much
        faster on most GPUs) or ``"float64"``.

    Outputs
    -------
    dict
        ``name``, ``description``, ``dtype``, ``loss``, ``value_and_grad`` and
        ``make_data`` (cloud -> the tuple the loss consumes).
    """
    from ..training import make_unravel_keep_dtype

    dtype = jnp.dtype(dtype)

    xmin = jnp.asarray(np.asarray(context["ps"][0]), dtype=dtype)
    xmax = jnp.asarray(np.asarray(context["ps"][1]), dtype=dtype)
    centres = 0.5 * (xmin + xmax)
    half_widths = 0.5 * (xmax - xmin)
    sigma = jnp.asarray(context["sigma_constraint"], dtype=dtype)

    unravel = make_unravel_keep_dtype(params_template, m)

    def dist(X):
        """Hard-constraint factor on a whole batch of points."""
        return jnp.prod(jnp.tanh(X / sigma) * jnp.tanh((1.0 - X) / sigma), axis=1)

    def u_values(params, X, m_take, n_take):
        """FBPINN value at every point, one row per (point, subdomain) pair."""
        xn = (X[n_take] - centres[m_take]) / half_widths[m_take]

        h = xn

        for W, b in params[:-1]:
            h = activation(jnp.einsum("sij,sj->si", W[m_take], h) + b[m_take])

        W, b = params[-1]
        v = (jnp.einsum("sij,sj->si", W[m_take], h) + b[m_take])[:, 0]

        window = jnp.where(
            jnp.all(jnp.abs(xn) < 1.0, axis=1),
            jnp.prod(((1.0 + jnp.cos(jnp.pi * xn)) / 2.0) ** 2, axis=1),
            0.0,
        )

        # Partition of unity as two segment sums (n_take is sorted).
        n_points = X.shape[0]
        numerator = jax.ops.segment_sum(
            v * window, n_take, n_points, indices_are_sorted=True
        )
        denominator = jax.ops.segment_sum(
            window, n_take, n_points, indices_are_sorted=True
        )

        return numerator / denominator * dist(X)

    def laplacian(params, X, m_take, n_take):
        """Lap u by nesting two JVPs per coordinate direction."""
        u = lambda Y: u_values(params, Y, m_take, n_take)

        total = jnp.zeros(X.shape[0], dtype=X.dtype)

        for j in range(X.shape[1]):
            direction = jnp.zeros_like(X).at[:, j].set(1.0)
            du = lambda Y, d=direction: jax.jvp(u, (Y,), (d,))[1]
            total = total + jax.jvp(du, (X,), (direction,))[1]

        return total

    def loss(theta, data):
        X, m_take, n_take, forcing = data
        residual = -laplacian(unravel(theta), X, m_take, n_take) - forcing

        return 0.5 * jnp.mean(residual * residual)

    def make_data(cloud):
        """Flatten the padded active sets into a sorted pair list."""
        takes_np = cloud["takes_np"]
        n_idx, slot = np.nonzero(takes_np >= 0)  # row-major: n_idx sorted
        m_idx = takes_np[n_idx, slot]

        return (
            jnp.asarray(cloud["X"], dtype=dtype),
            jnp.asarray(m_idx, dtype=jnp.int32),
            jnp.asarray(n_idx, dtype=jnp.int32),
            jnp.asarray(cloud["forcing"], dtype=dtype),
        )

    return {
        "name": "classical",
        "description": (
            "classical AD: pair-list FBPINN, nested-JVP Laplacian, "
            f"value_and_grad ({dtype.name})"
        ),
        "dtype": dtype,
        "loss": loss,
        "value_and_grad": jax.value_and_grad(loss),
        "make_data": make_data,
    }
