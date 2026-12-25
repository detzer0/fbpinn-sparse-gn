"""Colourings and the compressed Jacobian.

The decisive property is that *both* AD modes reproduce the dense Jacobian
exactly at the structurally nonzero positions, and that the gradient assembled
from the compressed data equals the dense ``J^T r``.
"""

from __future__ import annotations

import numpy as np
import pytest

from fbpinn_sparse_gn.coloring import color_sp_column, color_sp_row
from fbpinn_sparse_gn.sparse_ad import build_sparse_ad_objects, resolve_ad_mode


def test_row_colouring_is_structurally_orthogonal(geometry):
    """Rows of one colour must have pairwise disjoint active sets."""
    takes = geometry["takes_np"]
    colors, groups = color_sp_row(takes, geometry["m"])

    assert colors.shape == (takes.shape[0],)
    assert colors.min() >= 0

    for color_class in groups:
        seen = set()

        for row in color_class:
            active = set(int(a) for a in takes[row] if a >= 0)

            assert not (seen & active), "two rows of one colour share a block"
            seen |= active


def test_block_colouring_period_follows_the_overlap_ratio(geometry):
    """``C_blk = ceil(delta)^d`` and the scalar palette is ``c * n + p``."""
    block_size = 7

    for overlap_ratio, expected_period in ((1.6, 2), (2.0, 2), (2.4, 3)):
        column_colors, block_colors, num_colors = color_sp_column(
            geometry["n_dom"], block_size, overlap_ratio
        )

        assert int(block_colors.max()) + 1 == expected_period**2
        assert num_colors == expected_period**2 * block_size

        expected = (
            block_colors[:, None] * block_size
            + np.arange(block_size)[None, :]
        ).reshape(-1)
        assert np.array_equal(column_colors, expected)


def test_block_colouring_separates_co_active_blocks(geometry):
    """No residual row may touch two blocks of the same colour."""
    _, block_colors, _ = color_sp_column(geometry["n_dom"], 3, 1.6)

    for row in geometry["takes_np"]:
        active = [int(a) for a in row if a >= 0]
        colors = [int(block_colors[a]) for a in active]

        assert len(set(colors)) == len(colors)


def test_resolve_ad_mode_prefers_fewer_colours():
    assert resolve_ad_mode("auto", 100, 50) == "rev"
    assert resolve_ad_mode("auto", 50, 100) == "fwd"
    assert resolve_ad_mode("auto", 50, 50) == "fwd", "ties go to forward mode"
    assert resolve_ad_mode("fwd", 100, 1) == "fwd"
    assert resolve_ad_mode("rev", 1, 100) == "rev"


@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_compressed_jacobian_matches_the_dense_jacobian(
    context, dense_jacobian, mode
):
    """Both modes recover the exact nonzeros of the dense Jacobian."""
    objects = build_sparse_ad_objects(
        takes_np=context["cloud"]["takes_np"],
        m=context["m"],
        block_size=context["block_size"],
        residual_unscaled_flat=context["residual_unscaled_flat"],
        ravel=context["ravel"],
        residual_scale=context["residual_scale"],
        colorings=context["colorings"],
        mode=mode,
        fwd_jvp_batch_size=2,
        rev_color_chunk_size=3,
    )

    loss, J_data, residual = objects["sparse_ad_stage"](context["params"])
    recipe = objects["compressed_recipe"]
    block_size = context["block_size"]

    rows = np.asarray(recipe.row_ids)
    blocks = np.asarray(recipe.block_ids)
    columns = blocks[:, None] * block_size + np.arange(block_size)[None, :]

    recovered = np.asarray(J_data).reshape(-1, block_size)
    expected = dense_jacobian["J"][rows[:, None], columns]

    assert np.allclose(recovered, expected, rtol=0.0, atol=1e-11)
    assert np.allclose(np.asarray(residual), dense_jacobian["r"], atol=1e-14)

    expected_loss = 0.5 * float(dense_jacobian["r"] @ dense_jacobian["r"])
    assert np.isclose(float(loss), expected_loss, rtol=1e-12)


@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_assembled_gradient_matches_dense_jtr(context, dense_jacobian, mode):
    objects = build_sparse_ad_objects(
        takes_np=context["cloud"]["takes_np"],
        m=context["m"],
        block_size=context["block_size"],
        residual_unscaled_flat=context["residual_unscaled_flat"],
        ravel=context["ravel"],
        residual_scale=context["residual_scale"],
        colorings=context["colorings"],
        mode=mode,
    )

    _, J_data, residual = objects["sparse_ad_stage"](context["params"])
    jt_r = np.asarray(objects["rhs_stage"](J_data, residual))
    expected = dense_jacobian["J"].T @ dense_jacobian["r"]

    assert np.allclose(jt_r, expected, rtol=0.0, atol=1e-11)


def test_structural_zeros_really_are_zero(context, dense_jacobian):
    """Everything outside the predicted block pattern must vanish."""
    takes = context["cloud"]["takes_np"]
    block_size = context["block_size"]
    J = dense_jacobian["J"]

    mask = np.zeros(J.shape, dtype=bool)

    for row, active in enumerate(takes):
        for block in active[active >= 0]:
            mask[row, block * block_size : (block + 1) * block_size] = True

    assert np.max(np.abs(J[~mask])) == 0.0


def test_colouring_validation_rejects_a_bad_colouring(context):
    """A deliberately broken colouring must be caught, not silently used."""
    from fbpinn_sparse_gn.compressed_ad import prepare_compressed_ad_recipe

    broken = np.zeros_like(context["colorings"]["column_colors"])

    with pytest.raises(ValueError, match="[Cc]ollision"):
        prepare_compressed_ad_recipe(
            takes=context["cloud"]["takes_np"],
            K=context["m"],
            block_size=context["block_size"],
            mode="fwd",
            colors=broken,
        )
