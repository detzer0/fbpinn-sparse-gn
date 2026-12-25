"""Block-sparse assembly of the Gauss--Newton Gramian ``G = J^T J``.

Two storage formats are built from the same block-pair analysis of ``takes``:

* **Upper-triangular scalar CSR** (:func:`prepare_block_jtj_recipe`) for the
  sparse direct solver, which consumes a CSR matrix with a fixed pattern and
  changing values.
* **Dense upper block pairs** (:func:`prepare_block_gramian_recipe`), shape
  ``(n_block_pairs, n, n)``, for the iterative solver and the patch
  preconditioners, which only ever need block-level access.

Both exploit the structural result that ``G_{alpha beta}`` is nonzero only when
subdomains ``alpha`` and ``beta`` are co-active on some residual row, i.e. when
their grid indices satisfy ``||a_alpha - a_beta||_inf <= r_delta``.  Only the
upper block triangle ``alpha <= beta`` is stored; symmetry supplies the rest.

Numerically, each block is one small dense product

    ``G_{alpha beta} = sum_{q : alpha, beta in T_q} J_{(q,alpha)}^T J_{(q,beta)}``

over the memberships of :mod:`fbpinn_sparse_gn.compressed_ad`.  Block pairs are
bucketed by contribution count so that every bucket is one batched ``matmul``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ._arrays import to_host_array

__all__ = [
    "BlockJTJRecipe",
    "BlockGramianRecipe",
    "prepare_block_jtj_recipe",
    "prepare_block_gramian_recipe",
    "make_block_jtj_assembler",
    "make_damped_block_jtj_assembler",
    "make_block_gramian_blocks_assembler",
    "make_block_gramian_matvec",
]


# ======================================================================
# Recipe containers
# ======================================================================


@dataclass(frozen=True)
class BlockJTJRecipe:
    """Static recipe for upper-triangular CSR assembly of ``G = J^T J``."""

    shape: tuple[int, int]
    indptr: np.ndarray
    indices: np.ndarray

    # Each entry is
    #   (is_diagonal, left_memberships, right_memberships, value_bases)
    # where value_bases[b, i] is the CSR-data offset at which row i of
    # block b begins.
    buckets: tuple

    diag_positions: np.ndarray
    block_rows: np.ndarray
    block_cols: np.ndarray
    diag_pair_idx: np.ndarray
    diag_block_ids: np.ndarray

    n_valid_memberships: int
    n_block_pairs: int
    nse_G: int
    block_size: int
    triangle: str = "upper"


@dataclass(frozen=True)
class BlockGramianRecipe:
    """Iterative-only recipe for dense upper block-pair Gramian storage.

    This recipe deliberately omits the scalar CSR arrays required only by the
    direct solver.  It is accepted by ``make_block_gramian_blocks_assembler``
    and by the iterative/preconditioner stack.
    """

    shape: tuple[int, int]
    buckets: tuple
    block_rows: np.ndarray
    block_cols: np.ndarray
    diag_pair_idx: np.ndarray
    diag_block_ids: np.ndarray
    n_valid_memberships: int
    n_block_pairs: int
    block_size: int
    triangle: str = "upper"

    # Compatibility attributes expected only by the direct-solver path.
    indptr: object = None
    indices: object = None
    diag_positions: object = None
    nse_G: int = 0


# ======================================================================
# Block-pair analysis of the active sets
# ======================================================================


def _validate_takes_without_python_row_loop(takes_np, valid, K):
    """Reject duplicate active block ids with O(M*kmax) work."""
    if takes_np.shape[1] <= 1:
        return

    sentinel = np.int64(K)
    sorted_blocks = np.where(valid, takes_np, sentinel)
    sorted_blocks.sort(axis=1)
    duplicates = (
        (sorted_blocks[:, 1:] == sorted_blocks[:, :-1])
        & (sorted_blocks[:, 1:] != sentinel)
    )
    if np.any(duplicates):
        row = int(np.flatnonzero(np.any(duplicates, axis=1))[0])
        raise ValueError(
            f"Duplicate block id in takes row {row}. "
            "Deduplicate the active set first."
        )


def _prepare_block_pair_data(
    takes,
    K,
    *,
    index_dtype=np.int32,
    max_blocks_per_bucket=2048,
    row_chunk_size=100_000,
):
    """Prepare membership products and block-pair buckets without scalar CSR."""
    takes_np = to_host_array(takes, np.int64)
    if takes_np.ndim != 2:
        raise ValueError("takes must have shape (M, kmax)")

    M, kmax = takes_np.shape
    K = int(K)
    index_dtype = np.dtype(index_dtype)
    row_chunk_size = int(row_chunk_size)

    if K <= 0:
        raise ValueError("K must be positive.")
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive.")
    if index_dtype.kind != "i":
        raise TypeError("index_dtype must be a signed integer dtype.")

    valid = (takes_np >= 0) & (takes_np < K)
    _validate_takes_without_python_row_loop(takes_np, valid, K)

    n_valid = int(np.count_nonzero(valid))
    if n_valid > np.iinfo(index_dtype).max:
        raise OverflowError(
            f"{n_valid} memberships do not fit in {index_dtype}."
        )

    membership_id = np.full(takes_np.shape, -1, dtype=np.int64)
    membership_id[valid] = np.arange(n_valid, dtype=np.int64)

    # Only unordered slot pairs are needed.  If a row is not sorted by block
    # id, membership ids are swapped so the left factor always belongs to the
    # lower block id.
    slot_a, slot_b = np.triu_indices(kmax)
    slot_a = slot_a.astype(np.int64, copy=False)
    slot_b = slot_b.astype(np.int64, copy=False)

    key_parts = []
    left_parts = []
    right_parts = []

    for start in range(0, M, row_chunk_size):
        stop = min(start + row_chunk_size, M)
        takes_chunk = takes_np[start:stop]
        valid_chunk = valid[start:stop]
        membership_chunk = membership_id[start:stop]

        block_a = takes_chunk[:, slot_a]
        block_b = takes_chunk[:, slot_b]
        pair_valid = valid_chunk[:, slot_a] & valid_chunk[:, slot_b]

        if not np.any(pair_valid):
            continue

        membership_a = membership_chunk[:, slot_a]
        membership_b = membership_chunk[:, slot_b]
        swap = block_a > block_b

        lower_blocks = np.where(swap, block_b, block_a)[pair_valid]
        upper_blocks = np.where(swap, block_a, block_b)[pair_valid]
        left_ids = np.where(swap, membership_b, membership_a)[pair_valid]
        right_ids = np.where(swap, membership_a, membership_b)[pair_valid]

        key_parts.append(lower_blocks * np.int64(K) + upper_blocks)
        left_parts.append(left_ids)
        right_parts.append(right_ids)

    if key_parts:
        contribution_keys = np.concatenate(key_parts)
        left_membership = np.concatenate(left_parts)
        right_membership = np.concatenate(right_parts)
    else:
        contribution_keys = np.empty((0,), dtype=np.int64)
        left_membership = np.empty((0,), dtype=np.int64)
        right_membership = np.empty((0,), dtype=np.int64)

    diagonal_keys = np.arange(K, dtype=np.int64) * np.int64(K + 1)
    block_keys = np.union1d(np.unique(contribution_keys), diagonal_keys)
    block_rows = block_keys // K
    block_cols = block_keys % K
    n_block_pairs = int(block_keys.size)

    if n_block_pairs > np.iinfo(index_dtype).max:
        raise OverflowError(
            f"{n_block_pairs} block pairs do not fit in {index_dtype}."
        )

    if contribution_keys.size:
        segment_ids = np.searchsorted(block_keys, contribution_keys)
        if np.any(block_keys[segment_ids] != contribution_keys):
            raise RuntimeError("Failed to map block contributions.")

        permutation = np.argsort(segment_ids, kind="stable")
        segment_ids = segment_ids[permutation]
        left_membership = left_membership[permutation]
        right_membership = right_membership[permutation]
        counts = np.bincount(
            segment_ids,
            minlength=n_block_pairs,
        ).astype(np.int64)
    else:
        counts = np.zeros(n_block_pairs, dtype=np.int64)

    contribution_ptr = np.zeros(n_block_pairs + 1, dtype=np.int64)
    contribution_ptr[1:] = np.cumsum(counts)
    is_diagonal = block_rows == block_cols
    buckets = []

    positive_counts = np.unique(counts[counts > 0])
    for count_value_raw in positive_counts:
        count_value = int(count_value_raw)
        local_offsets = np.arange(count_value, dtype=np.int64)

        for diagonal_flag in (True, False):
            selected = np.flatnonzero(
                (counts == count_value) & (is_diagonal == diagonal_flag)
            ).astype(np.int32)
            if selected.size == 0:
                continue

            if max_blocks_per_bucket is None:
                chunks = (selected,)
            else:
                chunk_size = int(max_blocks_per_bucket)
                if chunk_size <= 0:
                    raise ValueError(
                        "max_blocks_per_bucket must be positive or None."
                    )
                chunks = tuple(
                    selected[index : index + chunk_size]
                    for index in range(0, selected.size, chunk_size)
                )

            for output_ids in chunks:
                contribution_indices = (
                    contribution_ptr[output_ids, None] + local_offsets[None, :]
                )
                left_bucket = left_membership[contribution_indices].astype(
                    np.int32, copy=False
                )
                right_bucket = right_membership[contribution_indices].astype(
                    np.int32, copy=False
                )

                # Tuple layout remains compatible with the legacy recipe:
                # (is_diagonal, left, right, value_bases, output_ids).
                buckets.append(
                    (
                        bool(diagonal_flag),
                        left_bucket,
                        right_bucket,
                        None,
                        output_ids.astype(np.int32, copy=False),
                    )
                )

    diag_pair_idx = np.flatnonzero(is_diagonal).astype(np.int32)
    diag_block_ids = block_rows[diag_pair_idx].astype(np.int32)

    if diag_pair_idx.size != K:
        raise RuntimeError(
            f"Expected {K} diagonal block pairs, got {diag_pair_idx.size}."
        )
    if not np.array_equal(diag_block_ids, np.arange(K, dtype=np.int32)):
        raise RuntimeError("Diagonal block-pair indices are not ordered.")

    return {
        "takes_np": takes_np,
        "valid": valid,
        "membership_id": membership_id,
        "n_valid": n_valid,
        "block_rows": block_rows.astype(np.int32),
        "block_cols": block_cols.astype(np.int32),
        "diag_pair_idx": diag_pair_idx,
        "diag_block_ids": diag_block_ids,
        "n_block_pairs": n_block_pairs,
        "buckets": tuple(buckets),
        "counts": counts,
        "contribution_ptr": contribution_ptr,
        "left_membership": left_membership,
        "right_membership": right_membership,
    }


# ======================================================================
# Recipe construction
# ======================================================================


def prepare_block_gramian_recipe(
    takes,
    K,
    block_size,
    *,
    index_dtype=np.int32,
    max_blocks_per_bucket=2048,
    row_chunk_size=100_000,
):
    """Prepare only the block-pair data required by iterative solvers.

    This is the recommended replacement for ``prepare_block_jtj_recipe`` when
    the direct CSR solver is not used.  It skips ``indptr``, ``indices``,
    ``value_bases`` and all scalar CSR construction.
    """
    K = int(K)
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    data = _prepare_block_pair_data(
        takes,
        K,
        index_dtype=index_dtype,
        max_blocks_per_bucket=max_blocks_per_bucket,
        row_chunk_size=row_chunk_size,
    )

    N = K * block_size
    return BlockGramianRecipe(
        shape=(N, N),
        buckets=data["buckets"],
        block_rows=data["block_rows"],
        block_cols=data["block_cols"],
        diag_pair_idx=data["diag_pair_idx"],
        diag_block_ids=data["diag_block_ids"],
        n_valid_memberships=data["n_valid"],
        n_block_pairs=data["n_block_pairs"],
        block_size=block_size,
        triangle="upper",
    )


def prepare_block_jtj_recipe(
    takes,
    K,
    block_size,
    *,
    index_dtype=np.int32,
    max_blocks_per_bucket=2048,
):
    """
    Prepare an upper-triangular CSR assembly recipe for

        G = J.T @ J.

    Only block pairs (k, l) with k <= l are stored.  Off-diagonal
    blocks are stored densely; only the upper triangle of every
    diagonal block is stored.

    The ordering of J_data is assumed to be membership-major:

        [all parameters of valid membership 0,
         all parameters of valid membership 1, ...].
    """
    takes_np = to_host_array(takes, np.int64)

    if takes_np.ndim != 2:
        raise ValueError("takes must have shape (M, kmax)")

    M, kmax = takes_np.shape
    K = int(K)
    bs = int(block_size)
    N = K * bs
    index_dtype = np.dtype(index_dtype)

    if K <= 0 or bs <= 0:
        raise ValueError("K and block_size must be positive")

    valid = (takes_np >= 0) & (takes_np < K)

    for q in range(M):
        row_blocks = takes_np[q, valid[q]]
        if np.unique(row_blocks).size != row_blocks.size:
            raise ValueError(
                f"Duplicate block id in takes row {q}. "
                "Deduplicate the active set first."
            )

    # Map every valid (residual row, active subdomain) incidence to the
    # corresponding block row in J_data.reshape(n_valid, bs).
    membership_id = -np.ones_like(takes_np, dtype=np.int64)
    membership_id[valid] = np.arange(
        np.count_nonzero(valid),
        dtype=np.int64,
    )
    n_valid = int(np.count_nonzero(valid))

    # --------------------------------------------------------------
    # 1. Enumerate only upper-triangular block products.
    # --------------------------------------------------------------
    slot_a, slot_b = np.meshgrid(
        np.arange(kmax, dtype=np.int64),
        np.arange(kmax, dtype=np.int64),
        indexing="ij",
    )
    slot_a = slot_a.ravel()
    slot_b = slot_b.ravel()

    block_a = takes_np[:, slot_a]
    block_b = takes_np[:, slot_b]

    pair_valid = (
        valid[:, slot_a]
        & valid[:, slot_b]
        & (block_a <= block_b)
    )

    left_membership = membership_id[:, slot_a][pair_valid]
    right_membership = membership_id[:, slot_b][pair_valid]

    contribution_rows = block_a[pair_valid]
    contribution_cols = block_b[pair_valid]
    contribution_keys = contribution_rows * np.int64(K) + contribution_cols

    # Force every diagonal block into the structural pattern so that
    # damping can always be inserted, even if a subdomain has no rows.
    diagonal_keys = np.arange(K, dtype=np.int64) * np.int64(K + 1)
    block_keys = np.union1d(np.unique(contribution_keys), diagonal_keys)

    block_rows = block_keys // K
    block_cols = block_keys % K
    n_block_pairs = int(block_keys.size)

    if np.any(block_rows > block_cols):
        raise RuntimeError("Internal error: non-upper block pair found")

    if contribution_keys.size:
        segment_ids = np.searchsorted(block_keys, contribution_keys)

        bad = (
            (segment_ids >= n_block_pairs)
            | (block_keys[segment_ids] != contribution_keys)
        )
        if np.any(bad):
            raise RuntimeError("Failed to map block contributions")

        perm = np.argsort(segment_ids, kind="stable")
        segment_ids = segment_ids[perm]
        left_membership = left_membership[perm]
        right_membership = right_membership[perm]

        counts = np.bincount(
            segment_ids,
            minlength=n_block_pairs,
        ).astype(np.int64)
    else:
        counts = np.zeros(n_block_pairs, dtype=np.int64)

    contribution_ptr = np.zeros(n_block_pairs + 1, dtype=np.int64)
    contribution_ptr[1:] = np.cumsum(counts)

    # --------------------------------------------------------------
    # 2. Construct upper-triangular scalar CSR structure.
    # --------------------------------------------------------------
    block_row_counts = np.bincount(
        block_rows,
        minlength=K,
    ).astype(np.int64)

    if np.any(block_row_counts == 0):
        raise RuntimeError("Every block row must contain its diagonal block")

    block_row_ptr = np.zeros(K + 1, dtype=np.int64)
    block_row_ptr[1:] = np.cumsum(block_row_counts)

    triangular_block_nnz = bs * (bs + 1) // 2
    nse_G = int(
        np.sum(
            (block_row_counts - 1) * (bs * bs)
            + triangular_block_nnz
        )
    )

    dtype_info = np.iinfo(index_dtype)
    if N - 1 > dtype_info.max or nse_G > dtype_info.max:
        raise OverflowError(
            f"The upper CSR structure does not fit in {index_dtype}. "
            "Use np.int64."
        )

    indptr = np.empty(N + 1, dtype=index_dtype)
    indices = np.empty(nse_G, dtype=index_dtype)

    # Compact replacement for the old three arrays of length nse_G.
    # Its size is only n_block_pairs * block_size.
    value_bases = np.full(
        (n_block_pairs, bs),
        -1,
        dtype=np.int64,
    )
    diag_positions = np.empty(N, dtype=np.int64)

    full_local_cols = np.arange(bs, dtype=np.int64)
    upper_local_cols = tuple(
        np.arange(i, bs, dtype=np.int64)
        for i in range(bs)
    )

    cursor = 0
    indptr[0] = 0

    for block_row in range(K):
        first = int(block_row_ptr[block_row])
        last = int(block_row_ptr[block_row + 1])
        block_ids = np.arange(first, last, dtype=np.int64)
        output_block_cols = block_cols[block_ids]

        # block_keys are lexicographically sorted.  In an upper block
        # row, the diagonal is therefore the first stored block.
        if output_block_cols[0] != block_row:
            raise RuntimeError(
                f"Missing leading diagonal block in block row {block_row}"
            )
        if np.any(output_block_cols[:-1] > output_block_cols[1:]):
            raise RuntimeError("Block columns are not sorted")

        diagonal_block_id = int(block_ids[0])

        for local_i in range(bs):
            scalar_row = block_row * bs + local_i

            # Upper triangle of diagonal block.
            value_bases[diagonal_block_id, local_i] = cursor
            diag_positions[scalar_row] = cursor

            diag_cols = upper_local_cols[local_i]
            n_diag = int(diag_cols.size)
            indices[cursor:cursor + n_diag] = (
                block_row * bs + diag_cols
            )
            cursor += n_diag

            # Full upper off-diagonal blocks.
            for block_id, block_col in zip(
                block_ids[1:],
                output_block_cols[1:],
            ):
                value_bases[block_id, local_i] = cursor
                indices[cursor:cursor + bs] = (
                    block_col * bs + full_local_cols
                )
                cursor += bs

            indptr[scalar_row + 1] = cursor

    if cursor != nse_G:
        raise RuntimeError(
            f"CSR construction mismatch: {cursor} != {nse_G}"
        )
    if np.any(value_bases < 0):
        raise RuntimeError("Some block-to-CSR offsets were not initialized")

    value_bases = value_bases.astype(index_dtype, copy=False)
    diag_positions = diag_positions.astype(index_dtype, copy=False)

    # --------------------------------------------------------------
    # 3. Bucket numerical products by contribution count and by
    #    diagonal/off-diagonal type.  Optional chunks control peak
    #    temporary memory during the batched block products.
    # --------------------------------------------------------------
    is_diagonal_block = block_rows == block_cols
    buckets = []

    positive_counts = np.unique(counts[counts > 0])

    for count_value in positive_counts:
        count_value = int(count_value)

        for is_diagonal in (True, False):
            selected = np.flatnonzero(
                (counts == count_value)
                & (is_diagonal_block == is_diagonal)
            ).astype(np.int32)

            if selected.size == 0:
                continue

            if max_blocks_per_bucket is None:
                chunks = (selected,)
            else:
                chunk_size = int(max_blocks_per_bucket)
                if chunk_size <= 0:
                    raise ValueError(
                        "max_blocks_per_bucket must be positive or None"
                    )
                chunks = tuple(
                    selected[i:i + chunk_size]
                    for i in range(0, selected.size, chunk_size)
                )

            for block_ids in chunks:
                left_bucket = np.stack(
                    [
                        left_membership[
                            contribution_ptr[bid]:contribution_ptr[bid + 1]
                        ]
                        for bid in block_ids
                    ],
                    axis=0,
                ).astype(np.int32)

                right_bucket = np.stack(
                    [
                        right_membership[
                            contribution_ptr[bid]:contribution_ptr[bid + 1]
                        ]
                        for bid in block_ids
                    ],
                    axis=0,
                ).astype(np.int32)

                base_bucket = value_bases[block_ids].astype(
                    index_dtype,
                    copy=False,
                )

                buckets.append(
                    (
                        bool(is_diagonal),
                        left_bucket,
                        right_bucket,
                        base_bucket,
                        block_ids.astype(np.int32),
                    )
                )

    diag_pair_idx = np.flatnonzero(block_rows == block_cols).astype(np.int32)
    diag_block_ids = block_rows[diag_pair_idx].astype(np.int32)

    if diag_pair_idx.size != K:
        raise RuntimeError(
            f"Expected {K} diagonal block pairs, got {diag_pair_idx.size}."
        )
    if not np.array_equal(diag_block_ids, np.arange(K, dtype=np.int32)):
        raise RuntimeError("Diagonal block-pair indices are not ordered by block id.")

    return BlockJTJRecipe(
        shape=(N, N),
        indptr=indptr,
        indices=indices,
        buckets=tuple(buckets),
        diag_positions=diag_positions,
        block_rows=block_rows.astype(np.int32),
        block_cols=block_cols.astype(np.int32),
        diag_pair_idx=diag_pair_idx,
        diag_block_ids=diag_block_ids,
        n_valid_memberships=n_valid,
        n_block_pairs=n_block_pairs,
        nse_G=nse_G,
        block_size=bs,
        triangle="upper",
    )


# ======================================================================
# Numerical assemblers
# ======================================================================


def make_block_jtj_assembler(recipe, *, conjugate=False):
    """
    Return a JIT-compiled numerical assembler for the upper triangle
    of G = J.T @ J.

    No arrays of length nse_G are captured for decompression.  A block
    is written directly to its CSR-data locations using compact row-base
    offsets.
    """
    if recipe.triangle != "upper":
        raise ValueError("This assembler expects an upper-triangular recipe")
    if recipe.indptr is None or recipe.indices is None or recipe.nse_G <= 0:
        raise ValueError(
            "This recipe has no scalar CSR structure. Use "
            "make_block_gramian_blocks_assembler for iterative solves, or "
            "prepare_block_jtj_recipe for the direct solver."
        )

    bs = int(recipe.block_size)
    n_valid = int(recipe.n_valid_memberships)
    nse_G = int(recipe.nse_G)

    prepared_buckets = tuple(
        (
            bool(bucket[0]),
            jnp.asarray(bucket[1], dtype=jnp.int32),
            jnp.asarray(bucket[2], dtype=jnp.int32),
            jnp.asarray(bucket[3], dtype=jnp.int32),
        )
        for bucket in recipe.buckets
    )

    local_j = jnp.arange(bs, dtype=jnp.int32)

    tri_i_np, tri_j_np = np.triu_indices(bs)
    tri_i = jnp.asarray(tri_i_np, dtype=jnp.int32)
    tri_j = jnp.asarray(tri_j_np, dtype=jnp.int32)
    tri_offset = tri_j - tri_i

    def assemble(J_data):
        J_blocks = jnp.reshape(J_data, (n_valid, bs))
        G_data = jnp.zeros((nse_G,), dtype=J_data.dtype)

        for is_diagonal, left_ids, right_ids, value_bases in prepared_buckets:
            # One bucket = many block pairs with the same contribution count,
            # so the whole bucket is a single batched outer-product sum
            #   G_{alpha beta} = sum_q J_{(q,alpha)}^T J_{(q,beta)}.
            L = J_blocks[left_ids]
            R = J_blocks[right_ids]

            if conjugate:
                L = jnp.conj(L)

            block_values = jnp.matmul(
                jnp.swapaxes(L, -1, -2),
                R,
            )

            # Write the block straight to its CSR value slots: row i of the
            # block starts at value_bases[:, i].

            if is_diagonal:
                positions = (
                    value_bases[:, tri_i]
                    + tri_offset[None, :]
                )
                values = block_values[:, tri_i, tri_j]
            else:
                positions = (
                    value_bases[:, :, None]
                    + local_j[None, None, :]
                )
                values = block_values

            G_data = G_data.at[positions.reshape(-1)].set(
                values.reshape(-1),
                unique_indices=True,
            )

        return G_data

    return jax.jit(assemble)


def make_damped_block_jtj_assembler(recipe, *, conjugate=False):
    """Return a JIT-compiled upper-triangular assembler for G + lam I."""
    assemble_G = make_block_jtj_assembler(
        recipe,
        conjugate=conjugate,
    )

    diag_positions = jnp.asarray(
        recipe.diag_positions,
        dtype=jnp.int32,
    )

    @jax.jit
    def assemble_damped(J_data, lam):
        # G_mu = G + lam I; diag_positions are the CSR slots of the diagonal.
        G_data = assemble_G(J_data)

        return G_data.at[diag_positions].add(lam)

    return assemble_damped

def make_block_gramian_blocks_assembler(recipe, *, conjugate=False):
    """
    Return a JIT-compiled assembler for dense Gramian block-pair storage.

    The output has shape
        (recipe.n_block_pairs, block_size, block_size).

    It stores the same upper block pairs as the CSR direct-solver recipe,
    but each block is stored as a dense matrix. This representation is
    used by iterative solvers and graph-aware preconditioners.
    """
    bs = int(recipe.block_size)
    n_valid = int(recipe.n_valid_memberships)
    n_block_pairs = int(recipe.n_block_pairs)

    prepared_buckets = tuple(
        (
            jnp.asarray(bucket[1], dtype=jnp.int32),
            jnp.asarray(bucket[2], dtype=jnp.int32),
            jnp.asarray(bucket[4], dtype=jnp.int32),
        )
        for bucket in recipe.buckets
    )

    diag_pair_idx = jnp.asarray(recipe.diag_pair_idx, dtype=jnp.int32)

    @jax.jit
    def assemble_blocks(J_data, mu):
        J_blocks = jnp.reshape(J_data, (n_valid, bs))
        G_blocks = jnp.zeros(
            (n_block_pairs, bs, bs),
            dtype=J_data.dtype,
        )

        for left_ids, right_ids, output_ids in prepared_buckets:
            L = J_blocks[left_ids]
            R = J_blocks[right_ids]

            if conjugate:
                L = jnp.conj(L)

            block_values = jnp.matmul(
                jnp.swapaxes(L, -1, -2),
                R,
            )

            G_blocks = G_blocks.at[output_ids].set(
                block_values,
                unique_indices=True,
            )

        # Damping: G_mu = G + mu I, applied to the diagonal block pairs only.
        eye = jnp.eye(bs, dtype=J_data.dtype)

        return G_blocks.at[diag_pair_idx].add(mu * eye[None, :, :])

    return assemble_blocks



# ======================================================================
# Block Gramian-vector product
# ======================================================================


def make_block_gramian_matvec(recipe):
    """Create a matvec closure ``v -> G_mu v`` for one fixed block pattern.

    Applies the symmetric operator from upper-triangular block storage only.
    For every stored pair ``(alpha, beta)``,

        ``y_alpha += G_{alpha beta} v_beta``,
        ``y_beta  += G_{alpha beta}^T v_alpha``   (off-diagonal pairs only)

    so the transpose product is evaluated exactly on the off-diagonal pairs and
    never wasted on the diagonal ones.  The damping ``mu I`` is already baked
    into the diagonal blocks by
    :func:`make_block_gramian_blocks_assembler`.

    Inputs
    ------
    recipe : BlockGramianRecipe or BlockJTJRecipe
        Supplies the block-pair pattern and the block size.

    Outputs
    -------
    callable
        ``matvec(blocks, vector)`` with ``blocks`` of shape
        ``(n_block_pairs, n, n)`` and ``vector`` of length ``K * n``.
    """
    bs = int(recipe.block_size)
    m = int(recipe.shape[0] // bs)

    block_a_np = np.asarray(recipe.block_rows, dtype=np.int32)
    block_b_np = np.asarray(recipe.block_cols, dtype=np.int32)

    if block_a_np.shape != block_b_np.shape:
        raise ValueError("recipe block-pair arrays have different shapes.")
    if np.any(block_a_np > block_b_np):
        raise ValueError("Expected upper-triangular block-pair storage.")

    offdiag_np = np.flatnonzero(block_a_np != block_b_np).astype(np.int32)

    block_a = jnp.asarray(block_a_np, dtype=jnp.int32)
    block_b = jnp.asarray(block_b_np, dtype=jnp.int32)
    offdiag = jnp.asarray(offdiag_np, dtype=jnp.int32)

    def matvec(blocks, vector):
        if blocks.shape[0] != block_a.shape[0]:
            raise ValueError(
                f"blocks has {blocks.shape[0]} entries; "
                f"expected {block_a.shape[0]}."
            )

        X = vector.reshape((m, bs))
        Y = jnp.zeros_like(X)

        # Stored (upper) contributions, including the diagonal blocks.
        upper = jnp.einsum(
            "kij,kj->ki",
            blocks,
            X[block_b],
        )
        Y = Y.at[block_a].add(upper)

        # Mirrored (lower) contributions from symmetry, off-diagonal only.
        if offdiag_np.size:
            lower = jnp.einsum(
                "kji,kj->ki",
                blocks[offdiag],
                X[block_a[offdiag]],
            )
            Y = Y.at[block_b[offdiag]].add(lower)

        return Y.reshape((m * bs,))

    return matvec
