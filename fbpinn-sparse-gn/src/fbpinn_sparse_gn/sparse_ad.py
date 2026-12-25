"""Structured sparse automatic differentiation for the FBPINN Jacobian.

The Gauss--Newton Jacobian ``J_R(theta)`` is never formed densely.  Instead one
*compressed* Jacobian is evaluated with a structurally orthogonal colouring and
immediately decompressed into membership-major ``J_data``, the layout described
in :mod:`fbpinn_sparse_gn.compressed_ad`.  That same array feeds both the
gradient ``J^T r`` and the block Gramian, so no scalar COO pattern is ever
materialised.

Forward mode (``mode="fwd"``)
    Blocks are coloured so that a residual row touches at most one block of
    each colour.  For every local parameter index ``p`` one JVP seed per block
    colour is formed, i.e. ``C_col = C_blk * n`` JVPs in total, and
    ``J[q, (alpha, p)]`` is read from the tangent of the colour of ``alpha``.
    Cost scales with the network width ``n``.

Reverse mode (``mode="rev"``)
    Rows are coloured so that rows of one colour have disjoint block supports.
    One VJP with the indicator cotangent of colour class ``c`` returns
    ``sum_{q in c} J[q, :]``, and each block segment of that sum belongs to
    exactly one row of the class, so ``J[q, (alpha, :)]`` is read off directly.
    ``C_row`` VJPs in total; cost is set by the overlap geometry, not by ``n``.

With ``mode="auto"`` the mode with fewer colours is selected per configuration.
Both counts are known before training, because the zonal collocation cloud is
fixed, so the choice costs nothing to make.

Memory knobs
------------
``jvp_batch_size`` splits the block colours of one local parameter into balanced
groups evaluated one vmapped pass at a time; ``color_chunk_size`` does the same
for reverse-mode colour classes.  Both trade wall time for peak memory and leave
the result bit-identical.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .coloring import color_sp_column, color_sp_row
from .compressed_ad import (
    make_jtr_assembler_from_jdata,
    prepare_compressed_ad_recipe,
)

__all__ = [
    "resolve_ad_mode",
    "compute_colorings",
    "make_structured_fwd_sparse_ad_stage",
    "make_structured_rev_sparse_ad_stage",
    "build_sparse_ad_objects",
]


# ======================================================================
# Colour counting and mode selection
# ======================================================================


def resolve_ad_mode(ad_mode, num_fwd_colors, num_rev_colors):
    """Pick the AD mode for one configuration.

    Inputs
    ------
    ad_mode : {"auto", "fwd", "rev"}
        Requested mode; ``"auto"`` selects the cheaper one.
    num_fwd_colors, num_rev_colors : int
        ``C_col`` (JVPs) and ``C_row`` (VJPs) of this configuration.

    Outputs
    -------
    str
        ``"fwd"`` or ``"rev"``.  Ties go to forward mode.
    """
    ad_mode = str(ad_mode).strip().lower()

    if ad_mode not in ("auto", "fwd", "rev"):
        raise ValueError("ad_mode must be 'auto', 'fwd' or 'rev'.")

    if ad_mode != "auto":
        return ad_mode

    return "rev" if int(num_rev_colors) < int(num_fwd_colors) else "fwd"


def compute_colorings(takes_np, n_dom, block_size, overlap_ratio, ad_mode="auto"):
    """Both colourings of one configuration, with their colour counts.

    Inputs
    ------
    takes_np : (M, kmax) int ndarray
        Active sets of the *scalar residual rows*.  For a system with ``N_eq``
        equations per point this is the point-level ``takes`` repeated ``N_eq``
        times along the row axis, since all equations at a point share an
        active set.
    n_dom : sequence[int]
        Subdomains per coordinate direction.
    block_size : int
        Scalar parameters ``n`` per subdomain.
    overlap_ratio : float
        Overlap ratio ``delta``; fixes the periodic block-colouring period.
    ad_mode : {"auto", "fwd", "rev"}, optional
        Requested AD mode.

    Outputs
    -------
    dict
        ``selected_mode``, ``column_colors``, ``block_colors``,
        ``num_block_colors``, ``num_fwd_colors``, ``row_colors``,
        ``num_rev_colors``.
    """
    n_dom = tuple(int(v) for v in np.asarray(n_dom).ravel())
    m = int(np.prod(n_dom))
    block_size = int(block_size)

    # --- Forward: periodic block colouring, refined by local parameter ---
    column_colors, block_colors, num_column_colors = color_sp_column(
        n_dom, block_size, overlap_ratio=float(overlap_ratio)
    )
    column_colors = np.asarray(column_colors, dtype=np.int64)
    block_colors = np.asarray(block_colors, dtype=np.int64)

    if block_colors.shape != (m,):
        raise ValueError(
            f"Expected one block color per subdomain, got {block_colors.shape}."
        )

    num_block_colors = int(np.max(block_colors)) + 1

    # The scalar palette must be exactly block_color * n + p.
    expected_column_colors = (
        block_colors[:, None] * block_size
        + np.arange(block_size, dtype=np.int64)[None, :]
    ).reshape(-1)

    if not np.array_equal(column_colors, expected_column_colors):
        raise ValueError(
            "color_sp_column did not return the block-color x local-parameter "
            "structure."
        )
    if int(num_column_colors) != num_block_colors * block_size:
        raise ValueError("Unexpected scalar color count.")

    # --- Reverse: greedy row colouring of the incidence graph ---
    row_colors, _ = color_sp_row(takes_np, m)
    row_colors = np.asarray(row_colors, dtype=np.int64).reshape(-1)

    if row_colors.shape != (takes_np.shape[0],):
        raise ValueError(
            f"Expected one row color per residual row, got {row_colors.shape}."
        )

    num_row_colors = int(np.max(row_colors)) + 1

    return {
        "selected_mode": resolve_ad_mode(
            ad_mode, num_column_colors, num_row_colors
        ),
        "column_colors": column_colors,
        "block_colors": block_colors,
        "num_block_colors": num_block_colors,
        "num_fwd_colors": int(num_column_colors),
        "row_colors": row_colors,
        "num_rev_colors": num_row_colors,
    }


# ======================================================================
# Forward-mode structured stage
# ======================================================================


def make_structured_fwd_sparse_ad_stage(
    residual_function,
    ravel_function,
    recipe,
    block_colors_host,
    num_block_colors,
    residual_scale_value,
    jvp_batch_size=None,
):
    """Build the forward-mode sparse-AD stage.

    Inputs
    ------
    residual_function : callable
        ``flat_params -> unscaled residual vector`` on the fixed cloud.
    ravel_function : callable
        Parameter pytree -> flat vector.
    recipe : CompressedADRecipe
        Forward-mode recipe from
        :func:`~fbpinn_sparse_gn.compressed_ad.prepare_compressed_ad_recipe`.
    block_colors_host : (K,) int ndarray
        Block colour of every subdomain.
    num_block_colors : int
        ``C_blk``.
    residual_scale_value : scalar
        Quadrature weight ``1/sqrt(N_Omega)`` applied to residual and Jacobian.
    jvp_batch_size : int or None, optional
        Maximum number of JVPs evaluated together; ``None`` evaluates all
        colours of a local parameter at once.

    Outputs
    -------
    callable
        JIT-compiled ``params -> (loss, J_data, residual)`` with ``J_data`` in
        membership-major order.
    """
    if recipe.mode != "fwd":
        raise ValueError("The structured stage requires a forward-mode recipe.")

    block_size_local = int(recipe.block_size)
    n_total_local = int(recipe.n_total)
    n_valid_memberships = int(recipe.n_valid_memberships)

    if n_total_local % block_size_local != 0:
        raise ValueError(
            "The total parameter count is not divisible by block_size."
        )

    n_blocks_local = n_total_local // block_size_local

    block_colors_host = np.asarray(block_colors_host, dtype=np.int32)

    if block_colors_host.shape != (n_blocks_local,):
        raise ValueError(
            f"block_colors has shape {block_colors_host.shape}, "
            f"expected ({n_blocks_local},)."
        )
    if int(np.max(block_colors_host)) + 1 != int(num_block_colors):
        raise ValueError("num_block_colors is inconsistent with block_colors.")

    row_ids_host = np.asarray(recipe.row_ids, dtype=np.int32)
    block_ids_host = np.asarray(recipe.block_ids, dtype=np.int32)

    if row_ids_host.shape != block_ids_host.shape:
        raise ValueError(
            "recipe.row_ids and recipe.block_ids must have identical shape."
        )
    if row_ids_host.size != n_valid_memberships:
        raise ValueError("The compact recipe membership count is inconsistent.")

    row_ids = jnp.asarray(row_ids_host, dtype=jnp.int32)
    block_ids = jnp.asarray(block_ids_host, dtype=jnp.int32)
    block_colors_device = jnp.asarray(block_colors_host, dtype=jnp.int32)

    membership_block_colors = block_colors_device[block_ids]
    block_scalar_bases = (
        jnp.arange(n_blocks_local, dtype=jnp.int32) * block_size_local
    )
    residual_scale_device = jnp.asarray(residual_scale_value)

    # JVP batching: the block colours of one local parameter are split into
    # n_groups balanced groups of at most jvp_batch_size colours; one vmapped
    # pass evaluates one group.  Peak memory scales with the group size.
    num_block_colors = int(num_block_colors)

    if jvp_batch_size is None or int(jvp_batch_size) >= num_block_colors:
        n_groups = 1
    else:
        n_groups = -(-num_block_colors // max(int(jvp_batch_size), 1))

    group_size = -(-num_block_colors // n_groups)

    @jax.jit
    def structured_sparse_ad_stage(params):
        flat_parameters = ravel_function(params)
        dtype = flat_parameters.dtype

        # One linearisation of the residual, reused by every seed direction.
        residual_unscaled, linear_function = jax.linearize(
            residual_function, flat_parameters
        )

        J_blocks = jnp.zeros(
            (n_valid_memberships, block_size_local), dtype=dtype
        )

        def local_parameter_body(local_parameter, J_blocks_current):
            # Column p of every block: scalar columns alpha * n + p.
            scalar_columns = block_scalar_bases + local_parameter

            def color_group_body(group, column):
                first_color = group * group_size

                # Seeds: one tangent per colour of this group.  Colours past
                # the last one give zero seeds and match no membership.
                local_block_color = block_colors_device - first_color
                in_group = (local_block_color >= 0) & (
                    local_block_color < group_size
                )

                seed_batch = jnp.zeros((group_size, n_total_local), dtype=dtype)
                seed_batch = seed_batch.at[
                    jnp.clip(local_block_color, 0, group_size - 1),
                    scalar_columns,
                ].set(in_group.astype(dtype))

                tangent_batch = jax.vmap(linear_function)(seed_batch)

                # Decompress: membership (q, alpha) reads the tangent of the
                # colour of alpha at row q.
                local_membership_color = membership_block_colors - first_color
                membership_in_group = (local_membership_color >= 0) & (
                    local_membership_color < group_size
                )
                values = tangent_batch[
                    jnp.clip(local_membership_color, 0, group_size - 1),
                    row_ids,
                ]

                return jnp.where(membership_in_group, values, column)

            column = jax.lax.fori_loop(
                0,
                n_groups,
                color_group_body,
                jnp.zeros((n_valid_memberships,), dtype=dtype),
            )

            return jax.lax.dynamic_update_slice(
                J_blocks_current,
                (column * residual_scale_device)[:, None],
                (0, local_parameter),
            )

        J_blocks = jax.lax.fori_loop(
            0, block_size_local, local_parameter_body, J_blocks
        )

        residual = residual_unscaled * residual_scale_device
        loss = 0.5 * jnp.inner(residual, residual)

        return loss, J_blocks.reshape(-1), residual

    return structured_sparse_ad_stage


# ======================================================================
# Reverse-mode structured stage
# ======================================================================


def make_structured_rev_sparse_ad_stage(
    residual_function,
    ravel_function,
    recipe,
    row_colors_host,
    num_row_colors,
    residual_scale_value,
    color_chunk_size,
):
    """Build the reverse-mode sparse-AD stage.

    Inputs
    ------
    residual_function, ravel_function, recipe, residual_scale_value
        As in :func:`make_structured_fwd_sparse_ad_stage`.  The recipe supplies
        only the membership arrays, which are mode independent.
    row_colors_host : (M,) int ndarray
        Row colour of every scalar residual row.
    num_row_colors : int
        ``C_row``.
    color_chunk_size : int
        Number of colour classes evaluated per vmapped VJP pass.

    Outputs
    -------
    callable
        JIT-compiled ``params -> (loss, J_data, residual)``.
    """
    block_size_local = int(recipe.block_size)
    n_total_local = int(recipe.n_total)
    n_valid_memberships = int(recipe.n_valid_memberships)

    if n_total_local % block_size_local != 0:
        raise ValueError(
            "The total parameter count is not divisible by block_size."
        )

    n_blocks_local = n_total_local // block_size_local

    row_ids_host = np.asarray(recipe.row_ids, dtype=np.int64)
    block_ids_host = np.asarray(recipe.block_ids, dtype=np.int64)
    row_colors_host = np.asarray(row_colors_host, dtype=np.int64).reshape(-1)
    num_row_colors = int(num_row_colors)

    if row_ids_host.size != n_valid_memberships:
        raise ValueError("The compact recipe membership count is inconsistent.")
    if row_colors_host.size <= int(row_ids_host.max(initial=0)):
        raise ValueError("row_colors does not cover every residual row.")
    if int(row_colors_host.max()) + 1 != num_row_colors:
        raise ValueError("num_row_colors is inconsistent with row_colors.")

    membership_colors_host = row_colors_host[row_ids_host]

    # Structural orthogonality: within one row colour, every block occurs once.
    keys = membership_colors_host * n_blocks_local + block_ids_host

    if np.unique(keys).size != keys.size:
        raise ValueError(
            "Row coloring is not structurally orthogonal: two rows of one "
            "color share a subdomain block."
        )

    chunk = min(int(color_chunk_size), num_row_colors)
    n_chunks = -(-num_row_colors // chunk)

    row_colors = jnp.asarray(row_colors_host, dtype=jnp.int32)
    membership_colors = jnp.asarray(membership_colors_host, dtype=jnp.int32)
    block_ids = jnp.asarray(block_ids_host, dtype=jnp.int32)
    chunk_offsets = jnp.arange(chunk, dtype=jnp.int32)
    residual_scale_device = jnp.asarray(residual_scale_value)

    @jax.jit
    def structured_sparse_ad_stage(params):
        flat_parameters = ravel_function(params)
        dtype = flat_parameters.dtype

        # One reverse-mode linearisation, reused by every cotangent.
        residual_unscaled, vjp_function = jax.vjp(
            residual_function, flat_parameters
        )

        def color_chunk_body(chunk_index, J_blocks_current):
            first_color = chunk_index * chunk
            colors = first_color + chunk_offsets

            # Indicator cotangents of the colour classes (colours past the last
            # class match no row and give a zero cotangent).
            cotangents = (row_colors[None, :] == colors[:, None]).astype(dtype)
            row_sums = jax.vmap(lambda c: vjp_function(c)[0])(cotangents)
            row_sums = row_sums.reshape(
                (chunk, n_blocks_local, block_size_local)
            )

            # Decompress: block alpha of the colour sum belongs to exactly one
            # row of that class, namely the row of membership (q, alpha).
            local_color = membership_colors - first_color
            in_chunk = (local_color >= 0) & (local_color < chunk)
            values = row_sums[jnp.clip(local_color, 0, chunk - 1), block_ids]

            return jnp.where(in_chunk[:, None], values, J_blocks_current)

        J_blocks = jax.lax.fori_loop(
            0,
            n_chunks,
            color_chunk_body,
            jnp.zeros((n_valid_memberships, block_size_local), dtype=dtype),
        )

        J_blocks = J_blocks * residual_scale_device
        residual = residual_unscaled * residual_scale_device
        loss = 0.5 * jnp.inner(residual, residual)

        return loss, J_blocks.reshape(-1), residual

    return structured_sparse_ad_stage


# ======================================================================
# Assembled stage: recipe + AD stage + gradient assembler
# ======================================================================


def build_sparse_ad_objects(
    *,
    takes_np,
    m,
    block_size,
    residual_unscaled_flat,
    ravel,
    residual_scale,
    colorings,
    mode=None,
    fwd_jvp_batch_size=None,
    rev_color_chunk_size=32,
):
    """Compact Jacobian recipe, structured AD stage and ``J^T r`` assembler.

    The membership arrays and the ``J^T r`` assembler always come from the
    forward-mode compact recipe, in both AD modes: they depend only on the
    active sets, and this is the ordering the Gramian recipe expects.

    Inputs
    ------
    takes_np : (M, kmax) int ndarray
        Active sets of the scalar residual rows.
    m : int
        Number of subdomains ``K``.
    block_size : int
        Scalar parameters ``n`` per subdomain.
    residual_unscaled_flat : callable
        ``flat_params -> unscaled residual`` on the fixed cloud.
    ravel : callable
        Parameter pytree -> flat vector.
    residual_scale : scalar
        Quadrature weight ``1/sqrt(N_Omega)``.
    colorings : dict
        Output of :func:`compute_colorings`.
    mode : {"fwd", "rev"} or None, optional
        Overrides ``colorings["selected_mode"]``.
    fwd_jvp_batch_size : int or None, optional
        Forward-mode JVP batch size ``B_fwd``.
    rev_color_chunk_size : int, optional
        Reverse-mode colour chunk size.

    Outputs
    -------
    dict
        ``ad_mode``, ``colorings``, ``compressed_recipe``, the colour counts,
        ``sparse_ad_stage`` and ``rhs_stage``.
    """
    mode = colorings["selected_mode"] if mode is None else mode

    compressed_recipe = prepare_compressed_ad_recipe(
        takes=takes_np,
        K=int(m),
        block_size=int(block_size),
        mode="fwd",
        colors=colorings["column_colors"],
        fwd_output_transposed=True,
    )
    assemble_jtr_from_jdata = make_jtr_assembler_from_jdata(compressed_recipe)

    if mode == "fwd":
        sparse_ad_stage = make_structured_fwd_sparse_ad_stage(
            residual_function=residual_unscaled_flat,
            ravel_function=ravel,
            recipe=compressed_recipe,
            block_colors_host=colorings["block_colors"],
            num_block_colors=colorings["num_block_colors"],
            residual_scale_value=residual_scale,
            jvp_batch_size=fwd_jvp_batch_size,
        )
    elif mode == "rev":
        sparse_ad_stage = make_structured_rev_sparse_ad_stage(
            residual_function=residual_unscaled_flat,
            ravel_function=ravel,
            recipe=compressed_recipe,
            row_colors_host=colorings["row_colors"],
            num_row_colors=colorings["num_rev_colors"],
            residual_scale_value=residual_scale,
            color_chunk_size=rev_color_chunk_size,
        )
    else:
        raise ValueError("mode must be 'fwd' or 'rev'.")

    @jax.jit
    def rhs_stage(J_data, residual):
        return assemble_jtr_from_jdata(J_data, residual)

    return {
        "ad_mode": mode,
        "colorings": colorings,
        "compressed_recipe": compressed_recipe,
        "num_block_colors": colorings["num_block_colors"],
        "num_fwd_colors": colorings["num_fwd_colors"],
        "num_rev_colors": colorings["num_rev_colors"],
        "num_ad_colors": colorings[f"num_{mode}_colors"],
        "sparse_ad_stage": sparse_ad_stage,
        "rhs_stage": rhs_stage,
    }
