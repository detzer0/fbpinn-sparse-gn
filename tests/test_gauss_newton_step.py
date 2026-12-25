"""The Gauss--Newton iteration end to end, without a GPU.

The direct solver needs cuDSS, so these tests drive the full iteration through
the iterative branch and check the properties that matter: the step is a
descent direction, the line search decreases the loss, and a handful of
iterations actually reduce the residual.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from fbpinn_sparse_gn.gn_utils import make_line_search_update, pack_params_by_subdomain
from fbpinn_sparse_gn.gramian import (
    make_block_gramian_blocks_assembler,
    prepare_block_gramian_recipe,
)
from fbpinn_sparse_gn.solvers import make_iterative_solve_stage
from fbpinn_sparse_gn.sparse_ad import build_sparse_ad_objects

MU = 1.0e-3


def _build_stages(context, geometry, preconditioner="king"):
    ad_objects = build_sparse_ad_objects(
        takes_np=context["cloud"]["takes_np"],
        m=context["m"],
        block_size=context["block_size"],
        residual_unscaled_flat=context["residual_unscaled_flat"],
        ravel=context["ravel"],
        residual_scale=context["residual_scale"],
        colorings=context["colorings"],
    )

    recipe = prepare_block_gramian_recipe(
        context["cloud"]["takes_np"], context["m"], context["block_size"]
    )
    assemble_blocks = make_block_gramian_blocks_assembler(recipe)

    solve_stage, _ = make_iterative_solve_stage(
        recipe,
        geometry["n_dom"],
        preconditioner_type=preconditioner,
        cg_tol=1e-10,
        cg_maxiter=2000,
    )

    line_search, _ = make_line_search_update(
        loss_fn=context["loss_tree"],
        dtype=context["cloud"]["X"].dtype,
        method="grid",
        num_grid_steps=31,
        grid_step_exponent_max=12.0,
    )

    return ad_objects, assemble_blocks, solve_stage, line_search


def test_packing_roundtrip_is_exact(context):
    theta, unravel, ravel, block_size = pack_params_by_subdomain(
        context["params"], context["m"]
    )

    assert theta.shape == (context["m"] * block_size,)

    roundtrip = ravel(unravel(theta))
    assert np.array_equal(np.asarray(roundtrip), np.asarray(theta))


def test_packing_is_subdomain_major(context):
    """Block ``alpha`` must occupy the contiguous slice ``[alpha*n, ...)``."""
    theta, unravel, _, block_size = pack_params_by_subdomain(
        context["params"], context["m"]
    )

    perturbed = np.asarray(theta).copy()
    perturbed[block_size : 2 * block_size] += 1.0

    original_leaves = [
        np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(unravel(theta))
    ]
    changed_leaves = [
        np.asarray(leaf)
        for leaf in jax.tree_util.tree_leaves(unravel(jnp.asarray(perturbed)))
    ]

    # Exactly subdomain 1 may differ in every leaf.
    for before, after in zip(original_leaves, changed_leaves):
        differing = np.flatnonzero(
            np.any(
                (before != after).reshape(before.shape[0], -1),
                axis=1,
            )
        )
        assert differing.tolist() == [1]


def test_gauss_newton_step_is_a_descent_direction(context, geometry):
    ad_objects, assemble_blocks, solve_stage, _ = _build_stages(
        context, geometry
    )

    _, J_data, residual = ad_objects["sparse_ad_stage"](context["params"])
    jt_r = ad_objects["rhs_stage"](J_data, residual)
    blocks = assemble_blocks(J_data, MU)

    step, _, _, converged = solve_stage(jt_r, blocks)

    assert bool(converged)

    # <J^T r, s> > 0, so theta - eta s decreases the loss for small eta.
    descent = float(jnp.vdot(jt_r, step))
    assert descent > 0.0


def test_a_few_gauss_newton_iterations_reduce_the_loss(context, geometry):
    ad_objects, assemble_blocks, solve_stage, line_search = _build_stages(
        context, geometry
    )

    params = context["params"]
    losses = []

    for _ in range(5):
        loss, J_data, residual = ad_objects["sparse_ad_stage"](params)
        jt_r = ad_objects["rhs_stage"](J_data, residual)
        blocks = assemble_blocks(J_data, MU)
        step, _, _, _ = solve_stage(jt_r, blocks)

        params, accepted_step, new_loss = line_search(
            params,
            context["unravel"](step),
            current_loss=loss,
            descent_measure=jnp.real(jnp.vdot(jt_r, step)),
        )

        losses.append(float(new_loss))

    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses}"


def test_line_search_never_increases_the_loss(context, geometry):
    ad_objects, assemble_blocks, solve_stage, line_search = _build_stages(
        context, geometry
    )

    loss, J_data, residual = ad_objects["sparse_ad_stage"](context["params"])
    jt_r = ad_objects["rhs_stage"](J_data, residual)
    blocks = assemble_blocks(J_data, MU)
    step, _, _, _ = solve_stage(jt_r, blocks)

    _, accepted_step, new_loss = line_search(
        context["params"],
        context["unravel"](step),
        current_loss=loss,
    )

    assert float(new_loss) <= float(loss)
    assert float(accepted_step) >= 0.0
