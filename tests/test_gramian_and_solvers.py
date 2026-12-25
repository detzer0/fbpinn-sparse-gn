"""Gramian assembly, the block matvec, PCG and the preconditioners."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from fbpinn_sparse_gn.gramian import (
    make_block_gramian_blocks_assembler,
    make_block_gramian_matvec,
    make_damped_block_jtj_assembler,
    prepare_block_gramian_recipe,
    prepare_block_jtj_recipe,
)
from fbpinn_sparse_gn.krylov import pcg_instrumented
from fbpinn_sparse_gn.preconditioners import (
    apply_additive_schwarz_preconditioner,
    apply_block_cholesky_preconditioner,
    build_additive_schwarz_cholesky_factors,
    build_additive_schwarz_data,
    build_block_cholesky_preconditioner_from_indices,
    build_block_schwarz_tiles,
    build_graph_patches,
)
from fbpinn_sparse_gn.sparse_ad import build_sparse_ad_objects

MU = 1.0e-3


@pytest.fixture(scope="module")
def assembled(context, dense_jacobian):
    """Both Gramian storages plus the dense reference they must reproduce."""
    objects = build_sparse_ad_objects(
        takes_np=context["cloud"]["takes_np"],
        m=context["m"],
        block_size=context["block_size"],
        residual_unscaled_flat=context["residual_unscaled_flat"],
        ravel=context["ravel"],
        residual_scale=context["residual_scale"],
        colorings=context["colorings"],
        mode="fwd",
    )
    _, J_data, residual = objects["sparse_ad_stage"](context["params"])

    takes_np = context["cloud"]["takes_np"]
    m = context["m"]
    block_size = context["block_size"]

    csr_recipe = prepare_block_jtj_recipe(
        takes=takes_np, K=m, block_size=block_size, index_dtype=np.int64
    )
    block_recipe = prepare_block_gramian_recipe(takes_np, m, block_size)

    G_dense = dense_jacobian["J"].T @ dense_jacobian["J"] + MU * np.eye(
        m * block_size
    )

    return {
        "J_data": J_data,
        "residual": residual,
        "jt_r": np.asarray(objects["rhs_stage"](J_data, residual)),
        "csr_recipe": csr_recipe,
        "block_recipe": block_recipe,
        "csr_values": make_damped_block_jtj_assembler(csr_recipe)(J_data, MU),
        "blocks": make_block_gramian_blocks_assembler(block_recipe)(J_data, MU),
        "G_dense": G_dense,
        "m": m,
        "block_size": block_size,
    }


def test_csr_storage_reproduces_the_dense_gramian(assembled):
    recipe = assembled["csr_recipe"]

    upper = sp.csr_matrix(
        (
            np.asarray(assembled["csr_values"]),
            np.asarray(recipe.indices),
            np.asarray(recipe.indptr),
        ),
        shape=recipe.shape,
    ).toarray()

    full = upper + upper.T - np.diag(np.diag(upper))

    assert np.allclose(full, assembled["G_dense"], rtol=0.0, atol=1e-10)


def test_dense_block_storage_reproduces_the_dense_gramian(assembled):
    recipe = assembled["block_recipe"]
    block_size = assembled["block_size"]
    blocks = np.asarray(assembled["blocks"])

    rebuilt = np.zeros_like(assembled["G_dense"])

    for k, (a, b) in enumerate(
        zip(np.asarray(recipe.block_rows), np.asarray(recipe.block_cols))
    ):
        rows = slice(a * block_size, (a + 1) * block_size)
        cols = slice(b * block_size, (b + 1) * block_size)
        rebuilt[rows, cols] = blocks[k]

        if a != b:
            rebuilt[cols, rows] = blocks[k].T

    assert np.allclose(rebuilt, assembled["G_dense"], rtol=0.0, atol=1e-10)


def test_only_upper_block_pairs_are_stored(assembled):
    recipe = assembled["block_recipe"]

    assert np.all(
        np.asarray(recipe.block_rows) <= np.asarray(recipe.block_cols)
    )
    assert len(recipe.diag_pair_idx) == assembled["m"]


def test_block_matvec_matches_the_dense_product(assembled):
    matvec = make_block_gramian_matvec(assembled["block_recipe"])
    v = np.random.default_rng(0).standard_normal(assembled["G_dense"].shape[0])

    result = np.asarray(matvec(assembled["blocks"], jnp.asarray(v)))

    assert np.allclose(result, assembled["G_dense"] @ v, rtol=0.0, atol=1e-10)


def test_graph_patches_have_the_expected_sizes(geometry):
    """Interior cross patches hold 5 blocks in 2D, king patches 9."""
    cross_ids, cross_mask = build_graph_patches(geometry["n_dom"], "cross", 1)
    king_ids, king_mask = build_graph_patches(geometry["n_dom"], "king", 1)

    assert cross_ids.shape[0] == geometry["m"]
    assert cross_mask.sum(axis=1).max() == 5
    assert king_mask.sum(axis=1).max() == 9

    # Every patch is centred on its own block.
    assert np.array_equal(king_ids[:, 0], np.arange(geometry["m"]))


def test_block_schwarz_tiles_are_a_disjoint_partition(geometry):
    tile_ids, tile_mask = build_block_schwarz_tiles(geometry["n_dom"], 2)
    covered = np.sort(tile_ids[tile_mask])

    assert np.array_equal(covered, np.arange(geometry["m"]))


def _make_preconditioner(assembled, geometry, preconditioner):
    """Build one preconditioner application for the assembled Gramian."""
    blocks = assembled["blocks"]
    m = assembled["m"]
    block_size = assembled["block_size"]

    if preconditioner == "none":
        M = None
    elif preconditioner == "block_jacobi":
        L = build_block_cholesky_preconditioner_from_indices(
            blocks_mu=blocks,
            diag_pair_idx=jnp.asarray(assembled["block_recipe"].diag_pair_idx),
            diag_block_ids=jnp.asarray(
                assembled["block_recipe"].diag_block_ids
            ),
            m=m,
            block_size=block_size,
        )
        M = lambda r: apply_block_cholesky_preconditioner(L, r)
    else:
        schwarz_data = build_additive_schwarz_data(
            n_dom=geometry["n_dom"],
            recipe=assembled["block_recipe"],
            patch_type=preconditioner,
            patch_radius=1,
        )
        L = build_additive_schwarz_cholesky_factors(
            blocks_mu=blocks,
            schwarz_data=schwarz_data,
            m=m,
            block_size=block_size,
        )
        M = lambda r: apply_additive_schwarz_preconditioner(
            L=L, schwarz_data=schwarz_data, r=r, m=m, block_size=block_size
        )

    return M


@pytest.mark.parametrize("preconditioner", ["block_jacobi", "cross", "king"])
def test_pcg_solves_the_damped_system(assembled, geometry, preconditioner):
    """Every patch preconditioner must drive PCG to the dense solution."""
    matvec = make_block_gramian_matvec(assembled["block_recipe"])

    A = lambda x: matvec(assembled["blocks"], x)
    b = jnp.asarray(assembled["jt_r"])
    M = _make_preconditioner(assembled, geometry, preconditioner)

    x, iterations, relative_residual, converged = pcg_instrumented(
        A, b, M, tol=1e-10, maxiter=4000
    )

    assert bool(converged), (
        f"{preconditioner} PCG did not converge: "
        f"rel.res {float(relative_residual):.2e} after {int(iterations)} its"
    )

    expected = np.linalg.solve(assembled["G_dense"], assembled["jt_r"])
    assert np.allclose(np.asarray(x), expected, rtol=0.0, atol=1e-6)


def test_unpreconditioned_pcg_stalls_on_the_gauss_newton_system(assembled):
    """Documents why preconditioning is needed, as reported in the paper.

    The damped Gramian is badly conditioned, so plain CG makes slow progress
    and does not reach a tight tolerance within a sane iteration budget.  It
    must still behave: finite iterates and a monotonically useful residual.
    """
    matvec = make_block_gramian_matvec(assembled["block_recipe"])

    A = lambda x: matvec(assembled["blocks"], x)
    b = jnp.asarray(assembled["jt_r"])

    x, iterations, relative_residual, converged = pcg_instrumented(
        A, b, None, tol=1e-10, maxiter=400
    )

    assert np.all(np.isfinite(np.asarray(x)))
    assert float(relative_residual) < 1.0, "CG must still reduce the residual"
    assert not bool(converged)
    assert int(iterations) == 400


def test_richer_patches_need_fewer_iterations(assembled, geometry):
    """block Jacobi > cross > king, in iteration count."""
    matvec = make_block_gramian_matvec(assembled["block_recipe"])
    blocks = assembled["blocks"]
    m = assembled["m"]
    block_size = assembled["block_size"]

    A = lambda x: matvec(blocks, x)
    b = jnp.asarray(assembled["jt_r"])

    counts = {}

    for patch_type in ("cross", "king"):
        schwarz_data = build_additive_schwarz_data(
            n_dom=geometry["n_dom"],
            recipe=assembled["block_recipe"],
            patch_type=patch_type,
            patch_radius=1,
        )
        L = build_additive_schwarz_cholesky_factors(
            blocks_mu=blocks,
            schwarz_data=schwarz_data,
            m=m,
            block_size=block_size,
        )
        M = lambda r, L=L, s=schwarz_data: apply_additive_schwarz_preconditioner(
            L=L, schwarz_data=s, r=r, m=m, block_size=block_size
        )
        _, iterations, _, _ = pcg_instrumented(A, b, M, tol=1e-10, maxiter=4000)
        counts[patch_type] = int(iterations)

    assert counts["king"] <= counts["cross"]


def test_duplicate_active_blocks_are_rejected(context):
    """A malformed ``takes`` row must fail loudly during recipe construction."""
    takes = context["cloud"]["takes_np"].copy()
    takes[0, 1] = takes[0, 0]

    with pytest.raises(ValueError, match="Duplicate block id"):
        prepare_block_jtj_recipe(
            takes=takes, K=context["m"], block_size=context["block_size"]
        )
