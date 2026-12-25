"""Structural colourings of the FBPINN Jacobian.

Compressed sparse AD needs a colouring in which structurally orthogonal objects
share a seed direction:

* **Column (block) colouring** -- forward mode.  Two parameter blocks may share
  a colour only if no residual row touches both.  On a regular partition the
  block graph is a Chebyshev neighbourhood of radius
  :math:`r_\\delta = \\lceil \\delta \\rceil - 1`, so the periodic colouring
  :math:`c(a_\\alpha) = a_\\alpha \\bmod p_\\delta`,
  :math:`p_\\delta = \\lceil \\delta \\rceil`, is valid and uses exactly
  :math:`C_{\\mathrm{blk}} = p_\\delta^{\\,d}` block colours and
  :math:`C_{\\mathrm{col}} = n\\,C_{\\mathrm{blk}}` scalar colours.
* **Row colouring** -- reverse mode.  Two residual rows may share a colour only
  if their active sets are disjoint; a greedy pass over the row-subdomain
  incidence graph gives :math:`C_{\\mathrm{row}}` colours.

Which mode is cheaper is a property of the configuration: forward mode scales
with the network width ``n``, reverse mode with the overlap geometry only.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = ["sparsity_detector", "color_sp_row", "color_sp_column"]


def sparsity_detector(takes, K, block_size):
    """Build a structural COO sparsity pattern from active sets.

    Inputs
    ------
    takes : (n_rows, kmax) int array
        Active block ids per row, padded with -1.
    K : int
        Number of blocks / subdomains.
    block_size : int
        Number of parameter columns per block.

    Outputs
    -------
    sp_rows, sp_cols : 1D int arrays
        COO sparsity pattern.
    """
    takes = jnp.asarray(takes)
    n_rows, _ = takes.shape

    # Valid memberships only (padding is -1).
    mask = (takes >= 0) & (takes < K)

    # Row index for each membership entry.
    row_ids = jnp.broadcast_to(
        jnp.arange(n_rows, dtype=jnp.int32)[:, None],
        takes.shape,
    )

    # Flatten valid (row, block) memberships.
    rows_flat = row_ids[mask].astype(jnp.int32)  # (n_active,)
    blocks_flat = takes[mask].astype(jnp.int32)  # (n_active,)

    # Expand each membership to all local columns in that block.
    local_cols = jnp.arange(block_size, dtype=jnp.int32)  # (block_size,)

    sp_rows = jnp.repeat(rows_flat, block_size)
    sp_cols = (
        jnp.repeat(blocks_flat, block_size) * block_size
        + jnp.tile(local_cols, rows_flat.shape[0])
    )

    return sp_rows, sp_cols


def color_sp_row(takes, K):
    """Row colouring for an FBPINN block-sparse Jacobian (reverse mode).

    Greedy colouring of the row-subdomain incidence graph: rows sharing a colour
    have pairwise disjoint active sets, so one VJP with the indicator cotangent
    of a colour class returns the sum of those rows and each block segment of
    that sum belongs to exactly one row.

    Inputs
    ------
    takes : (m, p) int ndarray
        Row-to-subdomain incidence array, padded with -1.
    K : int
        Number of subdomains.

    Outputs
    -------
    colors : (m,) int ndarray
        Colour assigned to each row.
    groups : list[np.ndarray]
        ``groups[c]`` = row indices having colour ``c``.
    """
    takes = np.asarray(takes, dtype=np.int64)
    m, _ = takes.shape
    K = int(K)

    # Row patterns: active subdomains for each collocation point.
    patterns = [tuple(int(s) for s in takes[i] if s >= 0) for i in range(m)]

    colors = -np.ones(m, dtype=np.int64)

    # masks[s] stores which colours are already used by rows touching subdomain s
    # as a bitmask, so the forbidden set of a row is a cheap OR over its pattern.
    masks = [0] * K

    # Harder rows first: rows touching more subdomains are coloured earlier.
    order = sorted(
        range(m),
        key=lambda i: (-len(patterns[i]), patterns[i], i),
    )

    i0 = 0

    while i0 < m:
        r0 = order[i0]
        pat = patterns[r0]

        # Process identical patterns as one run.
        i1 = i0 + 1

        while i1 < m and patterns[order[i1]] == pat:
            i1 += 1

        run_rows = np.asarray(order[i0:i1], dtype=np.int64)
        run_len = len(run_rows)

        # Rows with empty support conflict with nothing.
        if len(pat) == 0:
            colors[run_rows] = 0
            i0 = i1
            continue

        # Forbidden colours are those already used on any active subdomain.
        forbidden = 0

        for s in pat:
            forbidden |= masks[s]

        # Rows with identical nonempty patterns mutually conflict, so assign
        # distinct available colours.
        assigned_bits = 0
        f = forbidden
        run_colors = np.empty(run_len, dtype=np.int64)

        for t in range(run_len):
            bit = (~f) & (f + 1)  # lowest zero bit
            c = bit.bit_length() - 1

            run_colors[t] = c
            assigned_bits |= bit
            f |= bit

        colors[run_rows] = run_colors

        # Mark assigned colours as used for each active subdomain.
        for s in pat:
            masks[s] |= assigned_bits

        i0 = i1

    # Build the colour classes.
    num_colors = int(colors.max()) + 1 if m > 0 else 0

    if num_colors > 0:
        order_by_color = np.argsort(colors, kind="stable")
        counts = np.bincount(colors, minlength=num_colors)
        splits = np.cumsum(counts[:-1])
        groups = np.split(order_by_color, splits)
    else:
        groups = []

    return colors, groups


def color_sp_column(n_dom, block_size, overlap_ratio):
    """Periodic column colouring for a regular block-sparse Jacobian.

    The colouring is used for forward-mode sparse AD.  The colouring period is

        ``period = ceil(overlap_ratio)``

    For example, in 2D:
        ``1 < overlap_ratio < 2`` gives period 2 and ``4 * block_size`` colours,
        ``2 < overlap_ratio < 3`` gives period 3 and ``9 * block_size`` colours.

    Inputs
    ------
    n_dom : tuple[int, ...]
        Number of subdomains in each coordinate direction, e.g. ``(nx, ny)`` in
        2D and ``(nx, ny, nz)`` in 3D.
    block_size : int
        Number of scalar trainable parameters ``n`` per subdomain block.
    overlap_ratio : float
        FBPINN overlap ratio, which fixes the period through
        ``ceil(overlap_ratio)``.

    Outputs
    -------
    column_colors : (K * block_size,) int ndarray
        Colour assigned to each scalar parameter column, with
        ``K = prod(n_dom)``.
    block_colors : (K,) int ndarray
        Colour assigned to each subdomain block.
    num_column_colors : int
        Total number of scalar column colours ``C_col``.
    """
    n_dom = tuple(map(int, n_dom))
    block_size = int(block_size)
    overlap_ratio = float(overlap_ratio)

    if overlap_ratio <= 0.0:
        raise ValueError("overlap_ratio must be positive.")

    period = int(np.ceil(overlap_ratio))

    if period <= 0:
        raise ValueError("period must be positive.")

    dim = len(n_dom)
    K = int(np.prod(n_dom))

    block_colors = np.empty(K, dtype=np.int32)
    column_colors = np.empty(K * block_size, dtype=np.int32)

    local_ids = np.arange(block_size, dtype=np.int32)
    period_shape = (period,) * dim

    for multi_index in np.ndindex(*n_dom):
        block_id = np.ravel_multi_index(multi_index, n_dom)

        # Periodic block colour: the residue of the grid index modulo `period`.
        residue = tuple(i % period for i in multi_index)
        block_color = np.ravel_multi_index(residue, period_shape)

        block_colors[block_id] = block_color

        # Scalar colours refine block colours by the local parameter index, so
        # the pattern is block_color * n + p.
        start = block_id * block_size
        stop = start + block_size

        column_colors[start:stop] = block_color * block_size + local_ids

    num_column_colors = (period**dim) * block_size

    return column_colors, block_colors, num_column_colors
