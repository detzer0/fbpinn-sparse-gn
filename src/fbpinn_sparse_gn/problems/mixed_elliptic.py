"""Elliptic problem with oscillatory coefficients, in mixed (FOSLS) form.

    ``-div( K^eps (grad u + e_1) ) = f``  in ``Omega = (0,1)^2``,
    ``u = 0`` on ``dOmega``,
    ``f(x) = 10 exp(-100 |x - (1/2, 1/2)|^2)``.

Two coefficient fields are studied, both with ``eps = 0.05``:

``"periodic"``   ``K_per(x)  = 3 + cos(2 pi x_1/eps) cos(2 pi x_2/eps)``
``"diagonal"``   ``K_diag(x) = 1 / (2 + P sin(2 pi (x_1 - x_2)/eps))``, ``P = 1.6``

Introducing the flux ``phi = K^eps (grad u + e_1)`` gives the first-order system

    ``-div phi = f``,     ``phi - K^eps (grad u + e_1) = 0``,

whose weighted first-order system least-squares (FOSLS) residual is minimised:

    ``R(x; theta) = [ -div phi_theta - f ;
                      sqrt(lambda_flux) (phi_theta - K^eps (grad u_theta + e_1)) ]``.

This needs only **first**-order derivatives of the network outputs and never
differentiates the oscillatory coefficient, which would badly worsen the
conditioning; it also approximates the flux directly, a quantity of interest in
heat transfer.  There are ``N_eq = 3`` scalar residual rows per collocation
point and they share one active set, so the point-level ``takes`` is repeated
three times for the colourings and the Jacobian recipes.

``u`` and ``phi`` are carried by two separate FBPINN networks whose parameters
are grouped per subdomain, ``theta_alpha = (theta_u^alpha, theta_phi^alpha)``,
so a subdomain block contains all parameters of that subdomain and the whole
block-sparse machinery applies unchanged.  The Dirichlet condition is imposed
exactly by ``l(x) = 16 x_1 x_2 (1 - x_1)(1 - x_2)``.

Errors are reported against a stored P1 FEM reference and integrated with the
six-point Dunavant rule on the FEM triangles, so ``E_L2`` and ``E_H1`` are
honest ratios of integrals rather than nodal averages.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap

from ..decomposition import RectangularDecomposition, build_decomposition
from ..gn_utils import pack_params_by_subdomain
from ..model import fbpinn_branch, model_fns_from

__all__ = [
    "make_coefficient",
    "make_forcing",
    "make_hard_constraint",
    "compute_takes_for_points",
    "build_context",
    "make_classical_adam_backend",
]


# Partition-of-unity denominator guard used by the mixed model.  The two
# networks are evaluated at FEM nodes and quadrature points as well as at
# collocation points, and those can land numerically on a support boundary.
_DENOMINATOR_FLOOR = 1.0e-14


# ======================================================================
# Coefficient, forcing and hard constraint
# ======================================================================


def make_coefficient(kind, epsilon, coefficient_amplitude=1.6):
    """Return the scalar oscillatory coefficient ``K^eps``.

    Inputs
    ------
    kind : {"periodic", "diagonal"}
        ``"periodic"`` is the square-lattice coefficient
        ``3 + cos cos`` (range ``[2, 4]``, contrast 2); ``"diagonal"`` is
        ``1 / (2 + P sin(2 pi (x_1 - x_2)/eps))``, which varies along the
        diagonal and has contrast ``(2 + P)/(2 - P)``.
    epsilon : float
        Oscillation period ``eps``.
    coefficient_amplitude : float, optional
        ``P`` of the diagonal coefficient; must satisfy ``0 <= P < 2``.

    Outputs
    -------
    (coefficient_scalar, kappa_min, kappa_max)
        The per-point callable and the coefficient range.
    """
    kind = str(kind).strip().lower()
    epsilon = float(epsilon)

    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be positive and finite.")

    if kind == "periodic":

        def coefficient_scalar(x):
            # K_per(x) = 3 + cos(2 pi x1 / eps) cos(2 pi x2 / eps)
            return 3.0 + (
                jnp.cos(2.0 * jnp.pi * x[0] / epsilon)
                * jnp.cos(2.0 * jnp.pi * x[1] / epsilon)
            )

        return coefficient_scalar, 2.0, 4.0

    if kind == "diagonal":
        coefficient_amplitude = float(coefficient_amplitude)

        if not np.isfinite(coefficient_amplitude) or not (
            0.0 <= coefficient_amplitude < 2.0
        ):
            raise ValueError("coefficient_amplitude must satisfy 0 <= P < 2.")

        def coefficient_scalar(x):
            # K_diag(x) = 1 / (2 + P sin(2 pi (x1 - x2) / eps))
            return 1.0 / (
                2.0
                + coefficient_amplitude
                * jnp.sin(2.0 * jnp.pi * (x[0] - x[1]) / epsilon)
            )

        return (
            coefficient_scalar,
            1.0 / (2.0 + coefficient_amplitude),
            1.0 / (2.0 - coefficient_amplitude),
        )

    raise ValueError("kind must be 'periodic' or 'diagonal'.")


def make_forcing(source_amplitude=10.0, source_sharpness=100.0):
    """Centred Gaussian source ``f(x) = A exp(-s |x - (1/2, 1/2)|^2)``."""
    source_amplitude = float(source_amplitude)
    source_sharpness = float(source_sharpness)

    if not np.isfinite(source_sharpness) or source_sharpness <= 0.0:
        raise ValueError("source_sharpness must be positive and finite.")

    def forcing_scalar(x):
        return source_amplitude * jnp.exp(
            -source_sharpness * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2)
        )

    return forcing_scalar


def make_hard_constraint(kind="polynomial", a_wall=25.0, dtype=None):
    """Wall distance function ``l(x)``; zero on ``dOmega`` either way.

    Inputs
    ------
    kind : {"polynomial", "wall"}
        ``"polynomial"`` is ``l(x) = 16 x_1 (1 - x_1) x_2 (1 - x_2)``, the
        choice used in the paper.  ``"wall"`` is ``tanh(a_wall * l)``, which
        confines ``l`` to a boundary layer.
    a_wall : float, optional
        Steepness of the ``"wall"`` variant.
    dtype : optional
        Working dtype of ``a_wall``.

    Outputs
    -------
    callable
        ``l(x)`` for one point.

    Notes
    -----
    The bare polynomial equals 1 only at the centre and damps the whole domain;
    since ``grad u_theta = net grad l + l grad net`` that injects a smooth O(1)
    envelope everywhere.  The ``tanh`` modulation removes it: at ``a_wall = 10``
    the mean interior ``|grad l|`` drops to ``3e-4`` and ``l > 0.99`` on 66% of
    ``Omega``.
    """
    kind = str(kind).strip().lower()

    if kind not in ("polynomial", "wall"):
        raise ValueError("hard_constraint must be 'polynomial' or 'wall'.")

    wall_scale = None if kind == "polynomial" else jnp.asarray(a_wall, dtype=dtype)

    def hard_constraint_factor(x):
        x1, x2 = x[0], x[1]
        polynomial = 16.0 * x1 * (1.0 - x1) * x2 * (1.0 - x2)

        if wall_scale is None:
            return polynomial

        return jnp.tanh(wall_scale * polynomial)

    return hard_constraint_factor


def compute_takes_for_points(points, decomposition_params, batch_size=8192):
    """Active sets of arbitrary points (FEM nodes, quadrature points, probes).

    Batched on the host so that a multi-million-point reference mesh does not
    allocate one huge index array at once.
    """
    points = np.asarray(points, dtype=np.float64)
    chunks = []

    for start in range(0, points.shape[0], int(batch_size)):
        stop = min(start + int(batch_size), points.shape[0])
        chunks.append(
            np.asarray(
                jax.device_get(
                    RectangularDecomposition.inside_points(
                        decomposition_params,
                        jnp.asarray(points[start:stop]),
                    )
                ),
                dtype=np.int32,
            )
        )

    return np.concatenate(chunks, axis=0)


# ======================================================================
# Context builder
# ======================================================================


def build_context(
    overlap_ratio,
    *,
    reference,
    coefficient_scalar,
    forcing_scalar,
    n_dom,
    params_template,
    network,
    activation,
    N_pts,
    flux_weight,
    drift_vector=(1.0, 0.0),
    collocation_seed=0,
    ensure_one_point_per_zone=True,
    hard_constraint="polynomial",
    a_wall=25.0,
    quadrature_cell_stride=1,
    quadrature_batch_size=65_536,
    test_residual_stride=1,
    decomposition=RectangularDecomposition,
    verbose=True,
):
    """Build every overlap-dependent object of the mixed elliptic benchmark.

    Inputs
    ------
    overlap_ratio : float
        Overlap ratio ``delta``.
    reference : FEMReference
        Stored P1 FEM reference, see :mod:`fbpinn_sparse_gn.references`.
    coefficient_scalar, forcing_scalar : callable
        Per-point ``K^eps`` and ``f``.
    n_dom : sequence[int]
        Subdomains per coordinate direction.
    params_template : pytree
        ``{"field": ..., "flux": ...}`` initialisation fixing the structure.
    network, activation
        Local network class and activation.
    N_pts : int
        Collocation budget ``N_Omega``.
    flux_weight : float
        ``lambda_flux`` of the FOSLS functional; the paper uses ``eps^-2 = 400``.
    drift_vector : tuple, optional
        ``e_1`` or ``e_2``, selecting the cell problem.
    collocation_seed, ensure_one_point_per_zone : optional
        Zonal sampler options.
    hard_constraint, a_wall : optional
        See :func:`make_hard_constraint`.
    quadrature_cell_stride : int, optional
        Every ``stride``-th FEM triangle contributes *all* of its Gauss points,
        so the sub-sampled rule remains a proper quadrature rule.
    quadrature_batch_size : int, optional
        Quadrature points evaluated per scanned batch (a memory knob).
    test_residual_stride : int, optional
        Stride over the interior FEM nodes carrying the test residual.
    decomposition : class, optional
        Decomposition class.
    verbose : bool, optional
        Print the reference-grid summary.

    Outputs
    -------
    dict
        As for the Poisson context, plus ``takes_residual_np`` (the three-fold
        repeated active sets), ``quadrature_errors`` and the reference
        predictors.
    """
    overlap_ratio = float(overlap_ratio)
    n_dom = np.asarray(n_dom)
    dim = len(n_dom)
    m = int(np.prod(n_dom))
    residual_components_per_point = 1 + dim

    subdomain_xs, subdomain_ws, ps, static_params = build_decomposition(
        n_dom, overlap_ratio, dim=dim
    )

    coefficient_vmap = jax.vmap(coefficient_scalar, in_axes=0)
    forcing_vmap = jax.vmap(forcing_scalar, in_axes=0)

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

        return {
            "X": X,
            "takes": jnp.asarray(takes_np),
            "takes_np": np.asarray(takes_np, dtype=np.int32),
            "forcing": jnp.asarray(forcing_vmap(X)),
            "zone_mult": zone_mult,
            "n_zones": len(zones),
            "zone_counts": zone_counts,
        }

    cloud = sample_cloud(collocation_seed)
    dtype = cloud["X"].dtype

    # ------------------------------------------------------------------
    # Two-network hard-constrained FBPINN
    # ------------------------------------------------------------------

    model_fns = model_fns_from(decomposition, network, activation)
    hard_constraint_factor = make_hard_constraint(
        hard_constraint, a_wall=a_wall, dtype=dtype
    )

    def field_model(params, x, point_takes):
        """Scalar field ``u_theta(x)``, exactly zero on the boundary."""
        raw = fbpinn_branch(
            params["field"],
            static_params,
            x,
            point_takes,
            model_fns,
            denominator_floor=_DENOMINATOR_FLOOR,
        )

        return hard_constraint_factor(x) * jnp.squeeze(raw)

    def flux_model(params, x, point_takes):
        """Vector flux ``phi_theta(x)``; no boundary constraint."""
        raw = fbpinn_branch(
            params["flux"],
            static_params,
            x,
            point_takes,
            model_fns,
            denominator_floor=_DENOMINATOR_FLOOR,
        )

        return jnp.asarray(raw).reshape((dim,))

    flat_template, unravel, ravel, block_size = pack_params_by_subdomain(
        params_template, m
    )

    # Only first-order derivatives of the networks are ever needed.
    field_gradient_model = jax.jacfwd(field_model, argnums=1)
    flux_jacobian_model = jax.jacfwd(flux_model, argnums=1)

    sqrt_flux_weight = jnp.sqrt(jnp.asarray(flux_weight, dtype=dtype))
    drift = jnp.asarray(drift_vector, dtype=dtype)

    def mixed_residual_at_point(params, x, point_takes, forcing_value):
        """``[conservation, sqrt(lambda_flux) * constitutive]`` at one point."""
        phi = flux_model(params, x, point_takes)
        grad_u = field_gradient_model(params, x, point_takes)
        jac_phi = flux_jacobian_model(params, x, point_takes)

        # div phi is the trace of the flux Jacobian.
        conservation = -jnp.trace(jac_phi) - forcing_value
        constitutive = sqrt_flux_weight * (
            phi - coefficient_scalar(x) * (grad_u + drift)
        )

        return jnp.concatenate([jnp.asarray([conservation]), constitutive])

    residual_scale = jnp.asarray(1.0 / np.sqrt(N_pts), dtype=dtype)

    def residual_unscaled_data(flat_params, X, takes, forcing):
        params = unravel(flat_params)
        residual_by_point = vmap(
            mixed_residual_at_point,
            in_axes=(None, 0, 0, 0),
        )(params, X, takes, forcing)

        # Row-major flattening: point 0 rows 0..2, point 1 rows 0..2, ...
        return residual_by_point.reshape(-1)

    def loss_flat_data(flat_params, X, takes, forcing):
        residual = (
            residual_unscaled_data(flat_params, X, takes, forcing)
            * residual_scale
        )

        return 0.5 * jnp.inner(residual, residual)

    X_fixed = cloud["X"]
    takes_fixed = cloud["takes"]
    forcing_fixed = cloud["forcing"]

    def residual_unscaled_flat(flat_params):
        return residual_unscaled_data(
            flat_params, X_fixed, takes_fixed, forcing_fixed
        )

    @jax.jit
    def loss_tree(params):
        return loss_flat_data(
            ravel(params), X_fixed, takes_fixed, forcing_fixed
        )

    # All N_eq rows of a point share its active set, so the row-level
    # incidence array is the point-level one repeated N_eq times.
    takes_residual_np = np.repeat(
        cloud["takes_np"],
        repeats=residual_components_per_point,
        axis=0,
    ).astype(np.int32)

    # ------------------------------------------------------------------
    # FEM-reference diagnostics
    # ------------------------------------------------------------------

    interior_all = np.flatnonzero(reference.interior_mask)
    residual_ids = interior_all[::test_residual_stride]

    X_reference_all = jnp.asarray(reference.mesh_xy, dtype=dtype)
    takes_reference_all_np = compute_takes_for_points(
        reference.mesh_xy, decomposition_params=ps, batch_size=8192
    )

    if takes_reference_all_np.shape[1] != cloud["takes_np"].shape[1]:
        raise RuntimeError(
            "Training and reference active-set widths disagree: "
            f"{cloud['takes_np'].shape[1]} versus "
            f"{takes_reference_all_np.shape[1]}."
        )

    takes_reference_all = jnp.asarray(takes_reference_all_np)

    X_residual_test = X_reference_all[residual_ids]
    takes_residual_test = takes_reference_all[residual_ids]
    forcing_residual_test = jnp.asarray(
        forcing_vmap(X_residual_test), dtype=dtype
    )

    @jax.jit
    def predict_reference(params):
        return jax.vmap(field_model, in_axes=(None, 0, 0))(
            params, X_reference_all, takes_reference_all
        )

    @jax.jit
    def predict_flux_reference(params):
        return jax.vmap(flux_model, in_axes=(None, 0, 0))(
            params, X_reference_all, takes_reference_all
        )

    @jax.jit
    def test_diagnostics(params):
        """Conservation and constitutive test-residual norms, plus the loss.

        Both norms are reported **unweighted** -- the ``sqrt(lambda_flux)``
        factor is divided out again -- so they stay physical quantities and
        remain comparable across choices of ``flux_weight``.
        """
        residual_by_point = jax.vmap(
            mixed_residual_at_point,
            in_axes=(None, 0, 0, 0),
        )(
            params,
            X_residual_test,
            takes_residual_test,
            forcing_residual_test,
        )

        conservation = residual_by_point[:, 0]
        constitutive = residual_by_point[:, 1:] / sqrt_flux_weight
        mixed_test_loss = 0.5 * jnp.mean(
            jnp.sum(residual_by_point**2, axis=1)
        )

        return (
            jnp.sqrt(jnp.mean(conservation**2)),
            jnp.sqrt(jnp.mean(jnp.sum(constitutive**2, axis=1))),
            mixed_test_loss,
        )

    # --- Quadrature-grid relative errors -------------------------------
    # Every quadrature_cell_stride-th triangle contributes all of its Gauss
    # points, so the sub-sampled rule is still a quadrature rule on a subset of
    # cells and the relative norms below are honest ratios of integrals.
    quad = reference.quadrature
    quad_selection = np.flatnonzero(quad["cell"] % quadrature_cell_stride == 0)

    X_quad_np = quad["x"][quad_selection]
    w_quad_np = quad["w"][quad_selection]
    u_quad_np = quad["u"][quad_selection]
    grad_quad_np = quad["grad"][quad_selection]
    flux_quad_np = quad["flux"][quad_selection]

    takes_quad_np = compute_takes_for_points(
        X_quad_np, decomposition_params=ps, batch_size=8192
    )

    if np.any(np.all(takes_quad_np < 0, axis=1)):
        raise RuntimeError("Some quadrature points are covered by no subdomain.")

    # Pad to a whole number of batches; the padding carries zero weight.
    n_quad = X_quad_np.shape[0]
    batch = min(int(quadrature_batch_size), n_quad)
    n_batches = -(-n_quad // batch)
    pad = n_batches * batch - n_quad
    pad_ids = np.concatenate([np.arange(n_quad), np.zeros(pad, dtype=np.int64)])
    w_padded = np.concatenate([w_quad_np, np.zeros(pad, dtype=np.float64)])

    def _batched(array, dtype_out=None):
        out = np.asarray(array)[pad_ids]
        out = out.reshape((n_batches, batch) + out.shape[1:])

        return jnp.asarray(out, dtype=dtype_out)

    X_quad_b = _batched(X_quad_np, dtype)
    takes_quad_b = jnp.asarray(
        takes_quad_np[pad_ids].reshape(n_batches, batch, -1)
    )
    w_quad_b = jnp.asarray(w_padded.reshape(n_batches, batch), dtype=dtype)
    u_quad_b = _batched(u_quad_np, dtype)
    grad_quad_b = _batched(grad_quad_np, dtype)
    flux_quad_b = _batched(flux_quad_np, dtype)

    reference_sums = {
        key: float(np.sum(w_quad_np * value))
        for key, value in (
            ("l2", u_quad_np**2),
            ("h1_seminorm", np.sum(grad_quad_np**2, axis=1)),
            ("flux", np.sum(flux_quad_np**2, axis=1)),
        )
    }
    reference_sums["h1"] = reference_sums["l2"] + reference_sums["h1_seminorm"]

    reference_denominators = jnp.asarray(
        [
            reference_sums["l2"],
            reference_sums["h1_seminorm"],
            reference_sums["h1"],
            reference_sums["flux"],
        ],
        dtype=dtype,
    )

    basis_e1 = jnp.eye(dim, dtype=dtype)[0]
    basis_e2 = jnp.eye(dim, dtype=dtype)[1]

    def field_value_and_gradient(params, x, point_takes):
        """``u_theta(x)`` and ``grad u_theta(x)`` with two forward-mode JVPs.

        Not a naive gradient: ``jax.jvp`` differentiates only along the two
        coordinate directions, and ``field_model`` already restricts the
        evaluation to the (few) subdomains active at ``x``, so the cost is two
        local forward passes per point -- no dense Jacobian, no finite
        differences, no evaluation of inactive subdomains.
        """
        single_point = lambda y: field_model(params, y, point_takes)

        value, d1 = jax.jvp(single_point, (x,), (basis_e1,))
        _, d2 = jax.jvp(single_point, (x,), (basis_e2,))

        return value, jnp.stack([d1, d2])

    def quadrature_batch_sums(params, X_b, takes_b, w_b, u_b, grad_b, flux_b):
        """Weighted squared-error sums of one quadrature batch."""
        value, gradient = jax.vmap(
            field_value_and_gradient, in_axes=(None, 0, 0)
        )(params, X_b, takes_b)
        flux = jax.vmap(flux_model, in_axes=(None, 0, 0))(params, X_b, takes_b)

        d_value = value - u_b
        d_gradient = gradient - grad_b
        d_flux = flux - flux_b

        sum_l2 = jnp.sum(w_b * d_value**2)
        sum_h1_semi = jnp.sum(w_b * jnp.sum(d_gradient**2, axis=1))
        sum_flux = jnp.sum(w_b * jnp.sum(d_flux**2, axis=1))

        return jnp.stack([sum_l2, sum_h1_semi, sum_l2 + sum_h1_semi, sum_flux])

    @jax.jit
    def quadrature_errors(params):
        """``(E_L2, E_H1semi, E_H1, E_flux)`` on the FEM quadrature grid."""

        def body(carry, batch_data):
            return carry + quadrature_batch_sums(params, *batch_data), None

        totals, _ = jax.lax.scan(
            body,
            jnp.zeros((4,), dtype=dtype),
            (X_quad_b, takes_quad_b, w_quad_b, u_quad_b, grad_quad_b, flux_quad_b),
        )

        return jnp.sqrt(totals / reference_denominators)

    # --- Shape and hard-constraint checks before tracing the Jacobian ---
    probe_x = cloud["X"][0]
    probe_takes = cloud["takes"][0]
    probe_params = params_template

    probe_u = field_model(probe_params, probe_x, probe_takes)
    probe_phi = flux_model(probe_params, probe_x, probe_takes)
    probe_grad = field_gradient_model(probe_params, probe_x, probe_takes)
    probe_jac_phi = flux_jacobian_model(probe_params, probe_x, probe_takes)
    probe_residual = mixed_residual_at_point(
        probe_params, probe_x, probe_takes, cloud["forcing"][0]
    )

    if jnp.shape(probe_u) != ():
        raise ValueError(f"Field model must be scalar; got {jnp.shape(probe_u)}.")
    if probe_phi.shape != (dim,) or probe_grad.shape != (dim,):
        raise ValueError("Flux and field-gradient shapes are inconsistent.")
    if probe_jac_phi.shape != (dim, dim):
        raise ValueError("Flux Jacobian has the wrong shape.")
    if probe_residual.shape != (1 + dim,):
        raise ValueError("Mixed point residual has the wrong shape.")

    boundary_probes = jnp.asarray(
        [[0.0, 0.37], [1.0, 0.61], [0.22, 0.0], [0.73, 1.0]],
        dtype=dtype,
    )
    boundary_takes = jnp.asarray(
        compute_takes_for_points(np.asarray(boundary_probes), ps)
    )
    boundary_values = jax.vmap(field_model, in_axes=(None, 0, 0))(
        probe_params, boundary_probes, boundary_takes
    )

    if float(jnp.max(jnp.abs(boundary_values))) > 1.0e-12:
        raise RuntimeError("The scalar-field hard constraint is not exact.")

    if verbose:
        print(
            f"[delta={overlap_ratio:g}] reference nodes="
            f"{reference.mesh_xy.shape[0]:,}, error quadrature points="
            f"{n_quad:,} (cell stride {quadrature_cell_stride}, {n_batches} "
            f"batches of {batch:,}), interior test nodes={residual_ids.size:,}"
        )
        print(
            f"[delta={overlap_ratio:g}] quadrature subset: "
            f"sum(w)={float(w_quad_np.sum()):.6f}, "
            f"||u||={np.sqrt(reference_sums['l2']):.6e}, "
            f"|u|_H1={np.sqrt(reference_sums['h1_seminorm']):.6e}, "
            f"||phi||={np.sqrt(reference_sums['flux']):.6e}"
        )

    return {
        "overlap_ratio": overlap_ratio,
        "ps": ps,
        "static_params": static_params,
        "sample_cloud": sample_cloud,
        "cloud": cloud,
        "unravel": unravel,
        "ravel": ravel,
        "block_size": int(block_size),
        "n_total": int(flat_template.size),
        "residual_scale": residual_scale,
        "takes_residual_np": takes_residual_np,
        "residual_components_per_point": residual_components_per_point,
        "residual_unscaled_flat": residual_unscaled_flat,
        "loss_flat_data": loss_flat_data,
        "loss_tree": loss_tree,
        "field_model": field_model,
        "flux_model": flux_model,
        "mixed_residual_at_point": mixed_residual_at_point,
        "test_diagnostics": test_diagnostics,
        "quadrature_errors": quadrature_errors,
        "predict_reference": predict_reference,
        "predict_flux_reference": predict_flux_reference,
        "reference_takes_np": takes_reference_all_np,
        "n_quadrature_error_points": int(n_quad),
        "quadrature_reference_sums": reference_sums,
        "coefficient_vmap": coefficient_vmap,
        "forcing_vmap": forcing_vmap,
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
    coefficient_scalar,
    flux_weight,
    drift_vector=(1.0, 0.0),
    hard_constraint="polynomial",
    a_wall=25.0,
    dtype="float64",
):
    """Standard-PINN loss and gradient for the mixed system, for Adam.

    The two branches are evaluated on the flat ``(point, active subdomain)``
    pair list with batched ``einsum`` and ``segment_sum``; ``grad u`` and
    ``div phi`` come from one forward-mode JVP per coordinate direction, and
    the parameter gradient from a single ``jax.value_and_grad``.  No colouring,
    no padding -- the comparison is against how a first-order PINN code would
    actually be written.

    Inputs
    ------
    context : dict
        Output of :func:`build_context`.
    params_template : pytree
        ``{"field": ..., "flux": ...}``, fixing the structure.
    m : int
        Number of subdomains ``K``.
    activation : callable
        Hidden-layer activation.
    coefficient_scalar : callable
        Per-point ``K^eps``; vmapped here over the batch.
    flux_weight : float
        ``lambda_flux``.
    drift_vector : tuple, optional
        ``e_1`` or ``e_2``.
    hard_constraint, a_wall : optional
        Must match the context, or the two losses will disagree.
    dtype : str, optional
        ``"float32"`` or ``"float64"``.

    Outputs
    -------
    dict
        ``name``, ``description``, ``dtype``, ``loss``, ``value_and_grad`` and
        ``make_data``.
    """
    from ..training import make_unravel_keep_dtype

    dtype = jnp.dtype(dtype)

    xmin = jnp.asarray(np.asarray(context["ps"][0]), dtype=dtype)
    xmax = jnp.asarray(np.asarray(context["ps"][1]), dtype=dtype)
    centres = 0.5 * (xmin + xmax)
    half_widths = 0.5 * (xmax - xmin)

    unravel = make_unravel_keep_dtype(params_template, m)

    flux_weight_d = jnp.asarray(flux_weight, dtype=dtype)
    drift_d = jnp.asarray(drift_vector, dtype=dtype)

    wall_scale_d = (
        None
        if str(hard_constraint).strip().lower() == "polynomial"
        else jnp.asarray(a_wall, dtype=dtype)
    )

    coefficient_batched = jax.vmap(coefficient_scalar, in_axes=0)

    def dist(X):
        """Identical to ``hard_constraint_factor``, batched over points."""
        x1, x2 = X[:, 0], X[:, 1]
        polynomial = 16.0 * x1 * (1.0 - x1) * x2 * (1.0 - x2)

        if wall_scale_d is None:
            return polynomial

        return jnp.tanh(wall_scale_d * polynomial)

    def branch_values(branch_params, X, m_take, n_take):
        """One FBPINN branch at every point, via the sorted pair list."""
        xn = (X[n_take] - centres[m_take]) / half_widths[m_take]

        h = xn

        for W, b in branch_params[:-1]:
            h = activation(jnp.einsum("sij,sj->si", W[m_take], h) + b[m_take])

        W, b = branch_params[-1]
        pair_values = jnp.einsum("sij,sj->si", W[m_take], h) + b[m_take]

        window = jnp.where(
            jnp.all(jnp.abs(xn) < 1.0, axis=1),
            jnp.prod(((1.0 + jnp.cos(jnp.pi * xn)) / 2.0) ** 2, axis=1),
            0.0,
        )

        n_points = X.shape[0]
        numerator = jax.ops.segment_sum(
            pair_values * window[:, None],
            n_take,
            n_points,
            indices_are_sorted=True,
        )
        denominator = jax.ops.segment_sum(
            window, n_take, n_points, indices_are_sorted=True
        )

        return numerator / jnp.maximum(
            denominator[:, None], _DENOMINATOR_FLOOR
        )

    def field_values(params, X, m_take, n_take):
        return branch_values(params["field"], X, m_take, n_take)[:, 0] * dist(X)

    def flux_values(params, X, m_take, n_take):
        return branch_values(params["flux"], X, m_take, n_take)

    def mixed_quantities(params, X, m_take, n_take):
        """``phi``, ``grad u`` and ``div phi`` from one JVP per direction."""
        u_fn = lambda Y: field_values(params, Y, m_take, n_take)
        phi_fn = lambda Y: flux_values(params, Y, m_take, n_take)

        gradient_columns = []
        divergence = jnp.zeros((X.shape[0],), dtype=X.dtype)
        phi_value = None

        for j in range(X.shape[1]):
            direction = jnp.zeros_like(X).at[:, j].set(1.0)

            _, du = jax.jvp(u_fn, (X,), (direction,))
            phi_primal, dphi = jax.jvp(phi_fn, (X,), (direction,))

            if phi_value is None:
                phi_value = phi_primal

            gradient_columns.append(du)
            divergence = divergence + dphi[:, j]

        return phi_value, jnp.stack(gradient_columns, axis=1), divergence

    def loss(theta, data):
        X, m_take, n_take, forcing = data
        params = unravel(theta)

        phi, grad_u, div_phi = mixed_quantities(params, X, m_take, n_take)

        conservation = -div_phi - forcing
        constitutive = phi - coefficient_batched(X)[:, None] * (
            grad_u + drift_d[None, :]
        )

        return 0.5 * jnp.mean(
            conservation**2
            + flux_weight_d * jnp.sum(constitutive**2, axis=1)
        )

    def make_data(cloud):
        """Flatten the padded active sets into a sorted pair list."""
        takes_np = cloud["takes_np"]
        n_idx, slot = np.nonzero(takes_np >= 0)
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
            "classical AD: pair-list field/flux FBPINN, spatial JVPs, "
            f"value_and_grad ({dtype.name})"
        ),
        "dtype": dtype,
        "loss": loss,
        "value_and_grad": jax.value_and_grad(loss),
        "make_data": make_data,
    }
