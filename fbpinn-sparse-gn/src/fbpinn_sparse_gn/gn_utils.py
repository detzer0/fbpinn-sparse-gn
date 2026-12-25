"""Subdomain-major parameter packing and Gauss--Newton step-size control.

Two jobs that every Gauss--Newton run needs:

**Packing.**  :func:`pack_params_by_subdomain` flattens the parameter pytree in
*subdomain-major* order, ``[all leaves of block 0][all leaves of block 1] ...``.
This ordering is what makes the Jacobian block-sparse in the sense used
throughout the package: the columns of subdomain ``alpha`` are the contiguous
slice ``[alpha*n, (alpha+1)*n)`` of the global parameter vector.  Every leaf is
flattened once, so the traced graph scales with the number of pytree leaves
rather than with the number of subdomains ``K``.

**Step size.**  After the linear solve gives a direction ``s_k``, the update is
``theta_{k+1} = theta_k - eta_k s_k`` with ``eta_k`` from a line search over the
geometric grid ``{base^s}`` or from Armijo backtracking.  Both searches run
entirely on the accelerator (``lax.scan`` and ``lax.while_loop`` respectively)
and copy only the selected loss back to the host, so a search over 31 candidate
steps costs one host synchronisation, not 31.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "pack_params_by_subdomain",
    "normalize_step_size_method",
    "apply_step",
    "make_line_search_update",
]


# ======================================================================
# Subdomain-major parameter packing
# ======================================================================


def _leaf_block_size(shape):
    """Number of scalar entries after the leading subdomain axis."""
    return int(math.prod(shape[1:])) if len(shape) > 1 else 1


def pack_params_by_subdomain(train_params, m: int):
    """Flatten a parameter pytree in subdomain-major order.

    The returned ordering is exactly

    ``[all leaves of block 0][all leaves of block 1] ...``,

    so scalar parameter ``p`` of subdomain ``alpha`` sits at flat index
    ``alpha * block_size + p``.

    Inputs
    ------
    train_params : pytree
        Parameters whose every leaf has leading dimension ``m``.  For
        multi-field models (field plus flux, say) pass the combined pytree; the
        per-subdomain block then holds all fields of that subdomain.
    m : int
        Number of subdomain parameter blocks ``K``.

    Outputs
    -------
    theta : (m * block_size,) array
        The packed parameter vector.
    unravel_fn : callable
        Flat vector -> pytree.
    ravel_fn : callable
        Pytree -> flat vector.
    block_size : int
        Scalar parameters ``n`` per subdomain.
    """
    m = int(m)
    if m <= 0:
        raise ValueError("m must be positive.")

    leaves, treedef = jax.tree_util.tree_flatten(train_params)
    if not leaves:
        raise ValueError("train_params must contain at least one array leaf.")

    arrays = [jnp.asarray(leaf) for leaf in leaves]
    for leaf_id, array in enumerate(arrays):
        if array.ndim == 0:
            raise ValueError(
                f"Parameter leaf {leaf_id} is scalar; every leaf must have "
                "a leading subdomain axis."
            )
        if int(array.shape[0]) != m:
            raise ValueError(
                f"Parameter leaf {leaf_id} has leading dimension "
                f"{array.shape[0]}, expected m={m}."
            )

    leaf_shapes = tuple(tuple(int(v) for v in array.shape) for array in arrays)
    leaf_dtypes = tuple(array.dtype for array in arrays)
    leaf_sizes = tuple(_leaf_block_size(shape) for shape in leaf_shapes)
    block_size = int(sum(leaf_sizes))
    if block_size <= 0:
        raise ValueError("The per-subdomain parameter block is empty.")

    flat_dtype = jnp.result_type(*leaf_dtypes)
    split_points = tuple(np.cumsum(leaf_sizes[:-1], dtype=np.int64).tolist())

    def _leaf_matrix(array, leaf_id):
        expected_shape = leaf_shapes[leaf_id]
        if tuple(int(v) for v in array.shape) != expected_shape:
            raise ValueError(
                f"Parameter leaf {leaf_id} has shape {array.shape}, expected "
                f"{expected_shape}."
            )
        return array.reshape((m, leaf_sizes[leaf_id])).astype(flat_dtype)

    theta_blocks = jnp.concatenate(
        [_leaf_matrix(array, i) for i, array in enumerate(arrays)],
        axis=1,
    )
    theta = theta_blocks.reshape((m * block_size,))

    def unravel_fn(theta_flat):
        theta_flat = jnp.asarray(theta_flat)
        if theta_flat.ndim != 1:
            raise ValueError(
                f"theta_flat must be one-dimensional; got {theta_flat.shape}."
            )
        if int(theta_flat.shape[0]) != m * block_size:
            raise ValueError(
                f"theta_flat has length {theta_flat.shape[0]}, expected "
                f"{m * block_size}."
            )

        blocks = theta_flat.reshape((m, block_size))
        pieces = (
            jnp.split(blocks, split_points, axis=1)
            if split_points
            else (blocks,)
        )

        rebuilt_leaves = []
        for piece, shape, dtype in zip(pieces, leaf_shapes, leaf_dtypes):
            rebuilt_leaves.append(piece.reshape(shape).astype(dtype))

        return jax.tree_util.tree_unflatten(treedef, rebuilt_leaves)

    def ravel_fn(params):
        current_leaves, current_treedef = jax.tree_util.tree_flatten(params)
        if current_treedef != treedef:
            raise ValueError("The parameter pytree structure has changed.")
        if len(current_leaves) != len(leaf_shapes):
            raise ValueError("The parameter pytree leaf count has changed.")

        matrices = []
        for leaf_id, leaf in enumerate(current_leaves):
            matrices.append(_leaf_matrix(jnp.asarray(leaf), leaf_id))

        return jnp.concatenate(matrices, axis=1).reshape((m * block_size,))

    return theta, unravel_fn, ravel_fn, block_size


# ======================================================================
# Step-size update routines
# ======================================================================


def normalize_step_size_method(method):
    method = str(method).lower()

    if method in ("none", "full", "full_step", "off"):
        return "none"

    if method in ("grid", "grid_search", "line_grid"):
        return "grid"

    if method in ("armijo", "backtracking", "armijo_backtracking"):
        return "armijo"

    raise ValueError("method must be 'none', 'grid', or 'armijo'.")


def _apply_step_tree(params, tangent_params, step):
    """theta - eta * s, leaf by leaf."""
    return jax.tree_util.tree_map(
        lambda p, t: p - step * t,
        params,
        tangent_params,
    )


@jax.jit
def apply_step(params, tangent_params, step):
    return _apply_step_tree(params, tangent_params, step)


def make_line_search_update(
    loss_fn,
    dtype,
    *,
    method="grid",
    evaluate_loss_after_full_step=True,
    grid_step_base=0.5,
    grid_step_exponent_min=0.0,
    grid_step_exponent_max=30.0,
    num_grid_steps=10,
    armijo_alpha0=1.0,
    armijo_beta=0.5,
    armijo_c1=1.0e-4,
    armijo_max_backtracks=10,
):
    """Build a line-search update with one host synchronisation per search.

    Inputs
    ------
    loss_fn : callable
        ``loss_fn(params) -> scalar``, evaluated at each trial step.
    dtype : numpy dtype
        Working dtype of the step scalars.
    method : {"none", "grid", "armijo"}
        ``"none"`` takes the full step ``eta = 1``; ``"grid"`` scans the
        geometric grid; ``"armijo"`` backtracks until the sufficient-decrease
        condition ``L(theta - a s) <= L(theta) - c1 a <J^T r, s>`` holds.
    evaluate_loss_after_full_step : bool, optional
        Whether ``method="none"`` re-evaluates the loss after stepping.
    grid_step_base, grid_step_exponent_min, grid_step_exponent_max,
    num_grid_steps : optional
        Define the candidate grid ``base ** linspace(min, max, num)``.
    armijo_alpha0, armijo_beta, armijo_c1, armijo_max_backtracks : optional
        Armijo parameters.

    Outputs
    -------
    line_search_update : callable
        ``(params, tangent_params, *, current_loss, descent_measure=None) ->
        (new_params, step, new_loss)``.
    steps : array
        The candidate grid, for logging.

    Notes
    -----
    The fixed grid is a ``lax.scan`` and Armijo a ``lax.while_loop``, so both
    stay on the accelerator and only the final selected loss is copied back.
    """
    method = normalize_step_size_method(method)

    num_grid_steps = int(num_grid_steps)
    if num_grid_steps <= 0:
        raise ValueError("num_grid_steps must be positive.")

    steps = jnp.asarray(
        grid_step_base
        ** jnp.linspace(
            grid_step_exponent_min,
            grid_step_exponent_max,
            num_grid_steps,
        ),
        dtype=dtype,
    )

    armijo_alpha0 = jnp.asarray(armijo_alpha0, dtype=dtype)
    armijo_beta = jnp.asarray(armijo_beta, dtype=dtype)
    armijo_c1 = jnp.asarray(armijo_c1, dtype=dtype)
    armijo_max_backtracks = int(armijo_max_backtracks)
    if armijo_max_backtracks <= 0:
        raise ValueError("armijo_max_backtracks must be positive.")

    @jax.jit
    def _full_step_core(params, tangent_params, current_loss):
        step = jnp.asarray(1.0, dtype=dtype)
        new_params = _apply_step_tree(params, tangent_params, step)
        if evaluate_loss_after_full_step:
            new_loss = loss_fn(new_params)
        else:
            new_loss = jnp.asarray(current_loss, dtype=dtype)
        return new_params, step, new_loss

    @jax.jit
    def _grid_search_core(params, tangent_params, current_loss):
        current_loss = jnp.asarray(current_loss, dtype=dtype)
        zero_step = jnp.asarray(0.0, dtype=dtype)

        # Carry only two scalars. Candidate parameter pytrees and candidate
        # losses are not stacked or retained.
        initial_carry = (
            current_loss,
            zero_step,
        )

        def scan_body(carry, step):
            best_loss, best_step = carry

            trial_params = _apply_step_tree(
                params,
                tangent_params,
                step,
            )
            trial_loss = jnp.asarray(
                loss_fn(trial_params),
                dtype=dtype,
            )

            better = (
                jnp.isfinite(trial_loss)
                & (trial_loss < best_loss)
            )

            next_carry = (
                jnp.where(
                    better,
                    trial_loss,
                    best_loss,
                ),
                jnp.where(
                    better,
                    step,
                    best_step,
                ),
            )

            return next_carry, None

        (best_loss, best_step), _ = jax.lax.scan(
            scan_body,
            initial_carry,
            steps,
            unroll=1,
        )

        # Apply the selected step once after the scan.
        best_params = _apply_step_tree(
            params,
            tangent_params,
            best_step,
        )

        return best_params, best_step, best_loss

    @jax.jit
    def _armijo_core(params, tangent_params, current_loss, descent_measure):
        current_loss = jnp.asarray(current_loss, dtype=dtype)
        descent_measure = jnp.asarray(descent_measure, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        valid_input = (
            jnp.isfinite(current_loss)
            & jnp.isfinite(descent_measure)
            & (descent_measure > zero)
        )

        # iteration, alpha, best_step, best_loss, accepted, accepted_step,
        # accepted_loss
        state0 = (
            jnp.asarray(0, dtype=jnp.int32),
            armijo_alpha0,
            zero,
            current_loss,
            jnp.asarray(False),
            zero,
            current_loss,
        )

        def condition(state):
            iteration, _, _, _, accepted, _, _ = state
            return (
                (iteration < armijo_max_backtracks)
                & (~accepted)
                & valid_input
            )

        def body(state):
            (
                iteration,
                alpha,
                best_step,
                best_loss,
                accepted,
                accepted_step,
                accepted_loss,
            ) = state

            trial_params = _apply_step_tree(params, tangent_params, alpha)
            trial_loss = jnp.asarray(loss_fn(trial_params), dtype=dtype)
            finite = jnp.isfinite(trial_loss)
            armijo_rhs = current_loss - armijo_c1 * alpha * descent_measure
            accept_now = finite & (trial_loss <= armijo_rhs)
            improve = finite & (trial_loss < best_loss)

            return (
                iteration + 1,
                alpha * armijo_beta,
                jnp.where(improve, alpha, best_step),
                jnp.where(improve, trial_loss, best_loss),
                accepted | accept_now,
                jnp.where(accept_now, alpha, accepted_step),
                jnp.where(accept_now, trial_loss, accepted_loss),
            )

        final_state = jax.lax.while_loop(condition, body, state0)
        (
            _,
            _,
            best_step,
            best_loss,
            accepted,
            accepted_step,
            accepted_loss,
        ) = final_state

        selected_step = jnp.where(accepted, accepted_step, best_step)
        selected_loss = jnp.where(accepted, accepted_loss, best_loss)
        selected_step = jnp.where(valid_input, selected_step, zero)
        selected_loss = jnp.where(valid_input, selected_loss, current_loss)
        selected_params = _apply_step_tree(
            params,
            tangent_params,
            selected_step,
        )
        return selected_params, selected_step, selected_loss

    def full_step_update(params, tangent_params, *, current_loss):
        new_params, step, new_loss = _full_step_core(
            params,
            tangent_params,
            current_loss,
        )
        return new_params, step, float(jax.device_get(new_loss))

    def grid_line_search_update(params, tangent_params, *, current_loss):
        new_params, step, new_loss = _grid_search_core(
            params,
            tangent_params,
            current_loss,
        )
        return new_params, step, float(jax.device_get(new_loss))

    def armijo_backtracking_update(
        params,
        tangent_params,
        *,
        current_loss,
        descent_measure,
    ):
        new_params, step, new_loss = _armijo_core(
            params,
            tangent_params,
            current_loss,
            descent_measure,
        )
        return new_params, step, float(jax.device_get(new_loss))

    def line_search_update(
        params,
        tangent_params,
        *,
        current_loss,
        descent_measure=None,
    ):
        if method == "none":
            return full_step_update(
                params,
                tangent_params,
                current_loss=current_loss,
            )

        if method == "grid":
            return grid_line_search_update(
                params,
                tangent_params,
                current_loss=current_loss,
            )

        if method == "armijo":
            if descent_measure is None:
                raise ValueError("Armijo line search requires descent_measure.")
            return armijo_backtracking_update(
                params,
                tangent_params,
                current_loss=current_loss,
                descent_measure=descent_measure,
            )

        raise ValueError("method must be 'none', 'grid', or 'armijo'.")

    return line_search_update, steps
