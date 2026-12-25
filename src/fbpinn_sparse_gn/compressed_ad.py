"""Compact recovery recipes for compressed sparse automatic differentiation.

Decompression layer between a compressed Jacobian and the block Gramian.

Both AD modes produce a *compressed* Jacobian ``C``: forward mode one column per
scalar colour, reverse mode one row per row colour.  Because the colouring is
structurally orthogonal, every nonzero of the true Jacobian can be read back
from exactly one entry of ``C``.  This module builds the static index metadata
for that read-back and the kernels that use it:

``prepare_compressed_ad_recipe``
    Build static recovery metadata from ``takes`` and a colouring.

``make_compressed_membership_gatherer``
    Recover membership-major local Jacobian blocks from a compressed Jacobian.

``make_jtr_assembler_from_jdata``
    Assemble the gradient ``J^T r`` from membership-major Jacobian data.

The canonical data layout is **membership-major** ``J_data``:

    valid (row, block) memberships in row-major order,
    then local parameter columns 0, ..., block_size - 1.

A *membership* is one incidence ``(q, alpha)`` with ``alpha`` in the active set
``T_q`` of residual row ``q``.  Its Jacobian contribution is the dense
``1 x n`` block ``J[q, alpha*n : (alpha+1)*n]``.  This same ordering is consumed
unchanged by :mod:`fbpinn_sparse_gn.gramian`, so the AD stage, the gradient
assembly and the Gramian assembly never materialise a scalar COO pattern.

Memory note
-----------
A naive recipe expands every membership over all local parameters at
*construction* time.  For ``E`` memberships and block size ``n`` that is several
arrays of size ``E * n``.  The implementation below keeps only compact
``O(E + P)`` metadata and generates scalar columns inside bounded-memory JAX
kernels when a gatherer or assembler actually runs.  The legacy expanded
attributes (``cols``, ``flat_rows``, ``flat_cols``, forward ``color_ids``)
remain available as lazy views.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from ._arrays import to_host_array

__all__ = [
    "CompressedADRecipe",
    "prepare_compressed_ad_recipe",
    "make_compressed_membership_gatherer",
    "make_jtr_assembler_from_jdata",
    "recipe_storage_bytes",
    "expanded_recipe_storage_bytes",
]


# Memberships handled per fori_loop iteration when the vectorised path would
# exceed _DEFAULT_VECTORIZED_ENTRY_LIMIT scalar entries.
_DEFAULT_MEMBERSHIP_BATCH_SIZE = 16_384
_DEFAULT_VECTORIZED_ENTRY_LIMIT = 8_000_000
_LAZY_WARNING_BYTES = 512 * 2**20


# ======================================================================
# Lazy compatibility views for the legacy expanded recipe attributes
# ======================================================================


class _LazyExpandedArray:
    """Compatibility proxy for legacy expanded recipe attributes.

    Older code may inspect ``recipe.cols``, ``recipe.flat_rows``,
    ``recipe.flat_cols``, or forward-mode ``recipe.color_ids``.  Keeping those
    arrays eagerly would reintroduce the bottleneck.  This proxy reports the
    correct shape/dtype and materializes the exact legacy array only when an
    external caller explicitly converts or indexes it.
    """

    def __init__(
        self,
        kind,
        *,
        row_ids,
        block_ids,
        block_size,
        dtype,
        column_colors=None,
    ):
        self._kind = str(kind)
        self._row_ids = np.asarray(row_ids)
        self._block_ids = np.asarray(block_ids)
        self._block_size = int(block_size)
        self._dtype = np.dtype(dtype)
        self._column_colors = (
            None if column_colors is None else np.asarray(column_colors)
        )

        n_memberships = int(self._row_ids.size)

        if self._kind in ("cols", "color_ids"):
            self._shape = (n_memberships, self._block_size)
        elif self._kind in ("flat_rows", "flat_cols"):
            self._shape = (n_memberships * self._block_size,)
        else:
            raise ValueError(f"Unknown lazy-array kind {self._kind!r}.")

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return int(np.prod(self._shape, dtype=np.int64))

    @property
    def nbytes(self):
        return self.size * self._dtype.itemsize

    def __len__(self):
        return self._shape[0]

    def _materialize(self):
        if self.nbytes >= _LAZY_WARNING_BYTES:
            warnings.warn(
                f"Materializing legacy recipe.{self._kind} requires "
                f"approximately {self.nbytes / 2**30:.3f} GiB. "
                "The optimized gather/J^T r factories do not require this "
                "array.",
                RuntimeWarning,
                stacklevel=3,
            )

        local_columns = np.arange(self._block_size, dtype=self._dtype)

        if self._kind == "flat_rows":
            return np.repeat(
                self._row_ids.astype(self._dtype, copy=False),
                self._block_size,
            )

        columns = (
            self._block_ids.astype(self._dtype, copy=False)[:, None]
            * self._block_size
            + local_columns[None, :]
        )

        if self._kind == "cols":
            return columns

        if self._kind == "flat_cols":
            return columns.reshape(-1)

        if self._column_colors is None:
            raise RuntimeError(
                "Forward column colors are unavailable for lazy color_ids."
            )

        return self._column_colors[columns]

    def __array__(self, dtype=None, copy=None):
        array = self._materialize()

        if dtype is not None:
            array = array.astype(dtype, copy=False)

        if copy is True:
            array = array.copy()

        return array

    def __getitem__(self, item):
        return self._materialize()[item]

    def astype(self, dtype, copy=True):
        return self._materialize().astype(dtype, copy=copy)

    def reshape(self, *shape, **kwargs):
        return self._materialize().reshape(*shape, **kwargs)

    def ravel(self, *args, **kwargs):
        return self._materialize().ravel(*args, **kwargs)

    def __repr__(self):
        return (
            f"_LazyExpandedArray(kind={self._kind!r}, "
            f"shape={self._shape}, dtype={self._dtype})"
        )


@dataclass(frozen=True)
class CompressedADRecipe:
    """Static metadata for compressed-Jacobian recovery.

    The first eleven public attributes retain the original names and order.
    ``cols``, ``flat_rows``, ``flat_cols``, and forward-mode ``color_ids`` are
    lazy compatibility views rather than eagerly stored multi-gigabyte arrays.
    """

    mode: str
    row_ids: np.ndarray
    block_ids: np.ndarray
    color_ids: object
    cols: object
    flat_rows: object
    flat_cols: object
    n_valid_memberships: int
    n_total: int
    block_size: int
    fwd_output_transposed: bool

    # Added after the original fields, preserving positional compatibility.
    column_colors: Optional[np.ndarray] = None
    n_rows: Optional[int] = None
    n_blocks: Optional[int] = None
    compact_storage: bool = True


# ======================================================================
# Validation helpers
# ======================================================================


def _normalise_mode(mode):
    """Canonical AD mode name: ``'fwd'`` or ``'rev'``."""
    mode = str(mode).lower()

    if mode in ("reverse", "backward", "bwd"):
        return "rev"

    if mode in ("forward",):
        return "fwd"

    if mode not in ("rev", "fwd"):
        raise ValueError("mode must be 'rev' or 'fwd'.")

    return mode


def _validate_index_dtype(index_dtype, *, n_rows, n_blocks, n_total, n_valid):
    dtype = np.dtype(index_dtype)

    if dtype.kind not in "iu":
        raise TypeError(
            f"index_dtype must be an integer dtype; got {dtype}."
        )

    if dtype.kind == "u":
        raise TypeError(
            "index_dtype must be signed because padded/invalid indices use -1."
        )

    largest = max(
        0,
        int(n_rows) - 1,
        int(n_blocks) - 1,
        int(n_total) - 1,
        int(n_valid) - 1,
    )

    if largest > np.iinfo(dtype).max:
        raise OverflowError(
            f"index_dtype={dtype} cannot represent required index {largest}."
        )

    return dtype


def _compact_memberships(takes_np, K):
    """Extract row-major valid row--block memberships without a row grid."""
    valid = (takes_np >= 0) & (takes_np < K)
    row_ids, slots = np.nonzero(valid)
    block_ids = takes_np[row_ids, slots]
    return valid, row_ids, block_ids


def _has_duplicates_sorted(values, *, sentinel=None):
    if values.shape[-1] <= 1:
        return np.zeros(values.shape[:-1], dtype=bool)

    duplicate = values[..., 1:] == values[..., :-1]

    if sentinel is not None:
        duplicate &= values[..., 1:] != sentinel

    return np.any(duplicate, axis=-1)


def _validate_reverse_coloring(row_ids, block_ids, row_colors, K):
    """Validate that equal-colored rows never share an active block."""
    membership_colors = row_colors[row_ids]

    if row_ids.size == 0:
        return membership_colors

    keys = (
        membership_colors.astype(np.int64, copy=False)
        * np.int64(K)
        + block_ids.astype(np.int64, copy=False)
    )

    n_colors = int(np.max(row_colors)) + 1 if row_colors.size else 0
    key_space = n_colors * int(K)

    if key_space <= max(10_000_000, 4 * int(keys.size)):
        counts = np.bincount(keys, minlength=key_space)
        collision = bool(np.any(counts > 1))
    else:
        sorted_keys = np.sort(keys)
        collision = bool(
            sorted_keys.size > 1
            and np.any(sorted_keys[1:] == sorted_keys[:-1])
        )

    if collision:
        raise ValueError(
            "Reverse coloring collision: two rows with the same color "
            "share at least one active subdomain."
        )

    return membership_colors


def _structured_forward_block_colors(column_colors, K, block_size):
    """Recognise color_sp_column's block-color × local-index structure."""
    color_matrix = column_colors.reshape(K, block_size)
    local_ids = np.arange(block_size, dtype=color_matrix.dtype)
    first = color_matrix[:, 0]

    if np.any(first % block_size != 0):
        return None

    block_colors = first // block_size
    expected = block_colors[:, None] * block_size + local_ids[None, :]

    if not np.array_equal(color_matrix, expected):
        return None

    return block_colors.astype(np.int64, copy=False)


def _validate_structured_forward_coloring(takes_np, valid, block_colors):
    """Validate periodic block coloring in O(M * kmax) memory/work."""
    if takes_np.size == 0:
        return

    sentinel = np.int64(
        int(np.max(block_colors)) + 1 if block_colors.size else 0
    )

    safe_blocks = np.where(valid, takes_np, 0)
    active_colors = block_colors[safe_blocks]
    active_colors = np.where(valid, active_colors, sentinel)
    active_colors.sort(axis=1)

    duplicate_rows = _has_duplicates_sorted(
        active_colors,
        sentinel=sentinel,
    )

    if np.any(duplicate_rows):
        row = int(np.flatnonzero(duplicate_rows)[0])
        raise ValueError(
            "Forward coloring collision: residual row "
            f"{row} contains two active parameter blocks with the same "
            "block color."
        )


def _validate_generic_forward_coloring(
    takes_np,
    valid,
    column_colors,
    K,
    block_size,
    *,
    validation_chunk_size,
):
    """Exact bounded-memory validation for a generic scalar coloring."""
    color_matrix = column_colors.reshape(K, block_size)
    max_color = int(np.max(column_colors)) if column_colors.size else -1
    sentinel = np.int64(max_color + 1)
    local_count = int(takes_np.shape[1]) * int(block_size)

    for start in range(0, takes_np.shape[0], validation_chunk_size):
        stop = min(start + validation_chunk_size, takes_np.shape[0])
        valid_chunk = valid[start:stop]
        safe_blocks = np.where(valid_chunk, takes_np[start:stop], 0)

        scalar_colors = color_matrix[safe_blocks]
        scalar_valid = np.broadcast_to(
            valid_chunk[:, :, None],
            scalar_colors.shape,
        )

        scalar_colors = np.where(
            scalar_valid,
            scalar_colors,
            sentinel,
        ).reshape(stop - start, local_count)

        scalar_colors.sort(axis=1)

        duplicate_rows = _has_duplicates_sorted(
            scalar_colors,
            sentinel=sentinel,
        )

        if np.any(duplicate_rows):
            row = start + int(np.flatnonzero(duplicate_rows)[0])
            raise ValueError(
                "Forward coloring collision: residual row "
                f"{row} contains two active scalar parameter columns "
                "with the same color."
            )


# ======================================================================
# Recipe construction
# ======================================================================


def prepare_compressed_ad_recipe(
    takes,
    K,
    block_size,
    *,
    mode,
    colors,
    fwd_output_transposed=True,
    index_dtype=np.int32,
    validate_coloring=True,
    validation_chunk_size=256,
):
    """Prepare compact metadata for compressed-Jacobian recovery.

    Inputs
    ------
    takes : (M, kmax) int array
        Active subdomain ids per residual row, padded with -1.  For a system
        with ``N_eq`` equations per point this array is the point-level
        ``takes`` repeated ``N_eq`` times along the row axis.
    K : int
        Number of subdomain blocks.
    block_size : int
        Scalar parameters ``n`` per block.
    mode : {"fwd", "rev"}
        Which AD mode the compressed Jacobian will come from.
    colors : 1D int array
        Scalar column colours (length ``K * block_size``) in forward mode, row
        colours (length ``M``) in reverse mode.
    fwd_output_transposed : bool, optional
        Whether the forward-mode compressed Jacobian is stored as
        ``(colour, row)`` rather than ``(row, colour)``.
    index_dtype : numpy dtype, optional
        Signed integer dtype used for the stored index arrays.
    validate_coloring : bool, optional
        Check structural orthogonality of the colouring.  The check is exact and
        runs in bounded memory.
    validation_chunk_size : int, optional
        Row chunk used by the generic forward validation path.

    Outputs
    -------
    CompressedADRecipe
        Static metadata consumed by the gatherer and the ``J^T r`` assembler.
    """
    mode = _normalise_mode(mode)
    K = int(K)
    block_size = int(block_size)
    validation_chunk_size = int(validation_chunk_size)

    if K <= 0:
        raise ValueError("K must be positive.")

    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    if validation_chunk_size <= 0:
        raise ValueError("validation_chunk_size must be positive.")

    takes_np = to_host_array(takes, np.int64)
    colors_np = to_host_array(colors, np.int64)

    if takes_np.ndim != 2:
        raise ValueError(
            f"takes must have shape (M, kmax); got {takes_np.shape}."
        )

    if colors_np.ndim != 1:
        raise ValueError(
            f"colors must be one-dimensional; got {colors_np.shape}."
        )

    if colors_np.size and np.min(colors_np) < 0:
        raise ValueError("colors must be zero-based and nonnegative.")

    n_rows = int(takes_np.shape[0])
    n_total = K * block_size

    valid, row_ids_wide, block_ids_wide = _compact_memberships(takes_np, K)
    n_valid = int(row_ids_wide.size)

    index_dtype = _validate_index_dtype(
        index_dtype,
        n_rows=n_rows,
        n_blocks=K,
        n_total=n_total,
        n_valid=n_valid,
    )

    row_ids = row_ids_wide.astype(index_dtype, copy=False)
    block_ids = block_ids_wide.astype(index_dtype, copy=False)

    proxy_kwargs = dict(
        row_ids=row_ids,
        block_ids=block_ids,
        block_size=block_size,
        dtype=index_dtype,
    )

    cols_proxy = _LazyExpandedArray("cols", **proxy_kwargs)
    flat_rows_proxy = _LazyExpandedArray("flat_rows", **proxy_kwargs)
    flat_cols_proxy = _LazyExpandedArray("flat_cols", **proxy_kwargs)

    column_colors = None

    if mode == "rev":
        if colors_np.shape[0] != n_rows:
            raise ValueError(
                f"For rev mode, colors must have length M={n_rows}, "
                f"got {colors_np.shape[0]}."
            )

        if validate_coloring:
            membership_color_ids = _validate_reverse_coloring(
                row_ids_wide,
                block_ids_wide,
                colors_np,
                K,
            )
        else:
            membership_color_ids = colors_np[row_ids_wide]

        color_ids = membership_color_ids.astype(index_dtype, copy=False)

    else:
        if colors_np.shape[0] != n_total:
            raise ValueError(
                f"For fwd mode, colors must have length "
                f"n_total={n_total}, got {colors_np.shape[0]}."
            )

        if validate_coloring:
            block_colors = _structured_forward_block_colors(
                colors_np,
                K,
                block_size,
            )

            if block_colors is not None:
                _validate_structured_forward_coloring(
                    takes_np,
                    valid,
                    block_colors,
                )
            else:
                _validate_generic_forward_coloring(
                    takes_np,
                    valid,
                    colors_np,
                    K,
                    block_size,
                    validation_chunk_size=validation_chunk_size,
                )

        column_colors = colors_np.astype(index_dtype, copy=False)
        color_ids = _LazyExpandedArray(
            "color_ids",
            column_colors=column_colors,
            **proxy_kwargs,
        )

    return CompressedADRecipe(
        mode=mode,
        row_ids=row_ids,
        block_ids=block_ids,
        color_ids=color_ids,
        cols=cols_proxy,
        flat_rows=flat_rows_proxy,
        flat_cols=flat_cols_proxy,
        n_valid_memberships=n_valid,
        n_total=n_total,
        block_size=block_size,
        fwd_output_transposed=bool(fwd_output_transposed),
        column_colors=column_colors,
        n_rows=n_rows,
        n_blocks=K,
        compact_storage=True,
    )


# ======================================================================
# Storage diagnostics
# ======================================================================


def recipe_storage_bytes(recipe):
    """Return bytes occupied by eagerly stored NumPy recipe arrays."""
    arrays = [recipe.row_ids, recipe.block_ids]

    if isinstance(recipe.color_ids, np.ndarray):
        arrays.append(recipe.color_ids)

    if recipe.column_colors is not None:
        arrays.append(recipe.column_colors)

    return int(sum(array.nbytes for array in arrays))


def expanded_recipe_storage_bytes(recipe):
    """Estimate the legacy expanded index storage for comparison."""
    n_valid = int(recipe.n_valid_memberships)
    block_size = int(recipe.block_size)
    itemsize = np.dtype(recipe.row_ids.dtype).itemsize
    expanded_arrays = 3 + (1 if recipe.mode == "fwd" else 0)
    return expanded_arrays * n_valid * block_size * itemsize


# ======================================================================
# Decompression kernels
# ======================================================================


def _batch_layout(n_valid, requested_batch_size):
    """Static ``(batch_size, n_full_batches, remainder)`` loop layout."""
    batch_size = max(1, min(int(requested_batch_size), max(1, n_valid)))
    n_full_batches, remainder = divmod(n_valid, batch_size)

    return batch_size, n_full_batches, remainder


def make_compressed_membership_gatherer(
    recipe,
    *,
    membership_batch_size=_DEFAULT_MEMBERSHIP_BATCH_SIZE,
    vectorized_entry_limit=_DEFAULT_VECTORIZED_ENTRY_LIMIT,
):
    """Create a JIT function recovering membership-major ``J_data``.

    Inputs
    ------
    recipe : CompressedADRecipe
        Metadata from :func:`prepare_compressed_ad_recipe`.
    membership_batch_size : int, optional
        Memberships decompressed per loop iteration on the batched path.
    vectorized_entry_limit : int, optional
        Scalar-entry budget above which the batched path is used.

    Outputs
    -------
    callable
        ``gather(C) -> J_data`` with ``J_data`` of length
        ``n_valid_memberships * block_size``.
    """
    n_valid = int(recipe.n_valid_memberships)
    block_size = int(recipe.block_size)
    scalar_entries = n_valid * block_size

    if n_valid == 0:

        @jax.jit
        def gather_empty(C):
            return jnp.empty((0,), dtype=C.dtype)

        return gather_empty

    row_ids_np = np.asarray(recipe.row_ids, dtype=np.int32)
    block_ids_np = np.asarray(recipe.block_ids, dtype=np.int32)
    local_ids = jnp.arange(block_size, dtype=jnp.int32)
    column_colors_np = getattr(recipe, "column_colors", None)

    # Scalar column of membership (q, alpha) and local parameter p is
    # alpha * n + p; in reverse mode the compressed row is the row colour of q,
    # in forward mode the compressed column is the colour of that scalar column.

    if scalar_entries <= int(vectorized_entry_limit):
        row_ids = jnp.asarray(row_ids_np, dtype=jnp.int32)
        block_ids = jnp.asarray(block_ids_np, dtype=jnp.int32)

        if recipe.mode == "rev":
            membership_colors = jnp.asarray(
                np.asarray(recipe.color_ids, dtype=np.int32),
                dtype=jnp.int32,
            )

            @jax.jit
            def gather(C):
                columns = (
                    block_ids[:, None] * block_size
                    + local_ids[None, :]
                )
                return C[
                    membership_colors[:, None],
                    columns,
                ].reshape(-1)

            return gather

        if column_colors_np is None:
            color_ids = jnp.asarray(
                np.asarray(recipe.color_ids, dtype=np.int32),
                dtype=jnp.int32,
            )

            if recipe.fwd_output_transposed:

                @jax.jit
                def gather(C):
                    return C[color_ids, row_ids[:, None]].reshape(-1)

                return gather

            @jax.jit
            def gather(C):
                return C[row_ids[:, None], color_ids].reshape(-1)

            return gather

        column_colors = jnp.asarray(column_colors_np, dtype=jnp.int32)

        if recipe.fwd_output_transposed:

            @jax.jit
            def gather(C):
                columns = (
                    block_ids[:, None] * block_size
                    + local_ids[None, :]
                )
                color_ids = column_colors[columns]
                return C[color_ids, row_ids[:, None]].reshape(-1)

            return gather

        @jax.jit
        def gather(C):
            columns = (
                block_ids[:, None] * block_size
                + local_ids[None, :]
            )
            color_ids = column_colors[columns]
            return C[row_ids[:, None], color_ids].reshape(-1)

        return gather

    row_ids = jnp.asarray(row_ids_np, dtype=jnp.int32)
    block_ids = jnp.asarray(block_ids_np, dtype=jnp.int32)
    batch_size, n_full_batches, remainder = _batch_layout(
        n_valid,
        membership_batch_size,
    )
    exact_scalar_entries = n_valid * block_size

    if recipe.mode == "rev":
        membership_colors = jnp.asarray(
            np.asarray(recipe.color_ids, dtype=np.int32),
            dtype=jnp.int32,
        )

        @jax.jit
        def gather(C):
            output = jnp.empty((exact_scalar_entries,), dtype=C.dtype)

            def body(batch_index, output_array):
                membership_start = batch_index * batch_size
                scalar_start = membership_start * block_size

                block_chunk = jax.lax.dynamic_slice(
                    block_ids,
                    (membership_start,),
                    (batch_size,),
                )
                color_chunk = jax.lax.dynamic_slice(
                    membership_colors,
                    (membership_start,),
                    (batch_size,),
                )

                columns = (
                    block_chunk[:, None] * block_size
                    + local_ids[None, :]
                )
                values = C[color_chunk[:, None], columns].reshape(-1)

                return jax.lax.dynamic_update_slice(
                    output_array,
                    values,
                    (scalar_start,),
                )

            output = jax.lax.fori_loop(
                0,
                n_full_batches,
                body,
                output,
            )

            if remainder:
                membership_start = n_full_batches * batch_size
                scalar_start = membership_start * block_size
                block_tail = block_ids[membership_start:]
                color_tail = membership_colors[membership_start:]
                columns = (
                    block_tail[:, None] * block_size
                    + local_ids[None, :]
                )
                values = C[color_tail[:, None], columns].reshape(-1)
                output = jax.lax.dynamic_update_slice(
                    output,
                    values,
                    (scalar_start,),
                )

            return output

        return gather

    if column_colors_np is None:
        # Legacy manually-created forward recipe: preserve old behavior.
        color_ids = jnp.asarray(
            np.asarray(recipe.color_ids, dtype=np.int32),
            dtype=jnp.int32,
        )

        if recipe.fwd_output_transposed:

            @jax.jit
            def gather(C):
                return C[color_ids, row_ids[:, None]].reshape(-1)

            return gather

        @jax.jit
        def gather(C):
            return C[row_ids[:, None], color_ids].reshape(-1)

        return gather

    column_colors = jnp.asarray(column_colors_np, dtype=jnp.int32)

    @jax.jit
    def gather(C):
        output = jnp.empty((exact_scalar_entries,), dtype=C.dtype)

        def body(batch_index, output_array):
            membership_start = batch_index * batch_size
            scalar_start = membership_start * block_size

            row_chunk = jax.lax.dynamic_slice(
                row_ids,
                (membership_start,),
                (batch_size,),
            )
            block_chunk = jax.lax.dynamic_slice(
                block_ids,
                (membership_start,),
                (batch_size,),
            )

            columns = (
                block_chunk[:, None] * block_size
                + local_ids[None, :]
            )
            color_ids = column_colors[columns]

            if recipe.fwd_output_transposed:
                values = C[color_ids, row_chunk[:, None]]
            else:
                values = C[row_chunk[:, None], color_ids]

            return jax.lax.dynamic_update_slice(
                output_array,
                values.reshape(-1),
                (scalar_start,),
            )

        output = jax.lax.fori_loop(
            0,
            n_full_batches,
            body,
            output,
        )

        if remainder:
            membership_start = n_full_batches * batch_size
            scalar_start = membership_start * block_size
            row_tail = row_ids[membership_start:]
            block_tail = block_ids[membership_start:]
            columns = (
                block_tail[:, None] * block_size
                + local_ids[None, :]
            )
            color_ids = column_colors[columns]

            if recipe.fwd_output_transposed:
                values = C[color_ids, row_tail[:, None]]
            else:
                values = C[row_tail[:, None], color_ids]

            output = jax.lax.dynamic_update_slice(
                output,
                values.reshape(-1),
                (scalar_start,),
            )

        return output

    return gather


def make_jtr_assembler_from_jdata(
    recipe,
    *,
    membership_batch_size=_DEFAULT_MEMBERSHIP_BATCH_SIZE,
    vectorized_entry_limit=_DEFAULT_VECTORIZED_ENTRY_LIMIT,
):
    """Create a JIT assembler for the gradient ``J^T r``.

    Scatter-add of the membership blocks: membership ``(q, alpha)`` contributes
    ``r[q] * J_data[(q, alpha), :]`` to parameter block ``alpha``.  No scalar
    column indices are stored; they are generated inside the kernel.

    Inputs
    ------
    recipe : CompressedADRecipe
        Metadata from :func:`prepare_compressed_ad_recipe`.
    membership_batch_size, vectorized_entry_limit : int, optional
        As in :func:`make_compressed_membership_gatherer`.

    Outputs
    -------
    callable
        ``assemble(J_data, r) -> J^T r`` of length ``n_total = K * block_size``.
    """
    n_valid = int(recipe.n_valid_memberships)
    n_total = int(recipe.n_total)
    block_size = int(recipe.block_size)
    scalar_entries = n_valid * block_size

    if n_valid == 0:

        @jax.jit
        def assemble_empty(J_data, r):
            del r
            return jnp.zeros((n_total,), dtype=J_data.dtype)

        return assemble_empty

    row_ids_np = np.asarray(recipe.row_ids, dtype=np.int32)
    block_ids_np = np.asarray(recipe.block_ids, dtype=np.int32)
    local_ids = jnp.arange(block_size, dtype=jnp.int32)

    if scalar_entries <= int(vectorized_entry_limit):
        row_ids = jnp.asarray(row_ids_np, dtype=jnp.int32)
        block_ids = jnp.asarray(block_ids_np, dtype=jnp.int32)

        @jax.jit
        def assemble(J_data, r):
            # (J^T r)_{alpha} = sum_{q : alpha in T_q} r_q * J_{(q, alpha), :}
            J_blocks = J_data.reshape((-1, block_size))
            values = J_blocks * r[row_ids, None]
            columns = (
                block_ids[:, None] * block_size
                + local_ids[None, :]
            )

            return jnp.zeros(
                (n_total,),
                dtype=J_data.dtype,
            ).at[columns.reshape(-1)].add(values.reshape(-1))

        return assemble

    row_ids = jnp.asarray(row_ids_np, dtype=jnp.int32)
    block_ids = jnp.asarray(block_ids_np, dtype=jnp.int32)
    batch_size, n_full_batches, remainder = _batch_layout(
        n_valid,
        membership_batch_size,
    )

    @jax.jit
    def assemble(J_data, r):
        output = jnp.zeros((n_total,), dtype=J_data.dtype)

        def body(batch_index, output_array):
            membership_start = batch_index * batch_size
            scalar_start = membership_start * block_size

            row_chunk = jax.lax.dynamic_slice(
                row_ids,
                (membership_start,),
                (batch_size,),
            )
            block_chunk = jax.lax.dynamic_slice(
                block_ids,
                (membership_start,),
                (batch_size,),
            )
            J_chunk = jax.lax.dynamic_slice(
                J_data,
                (scalar_start,),
                (batch_size * block_size,),
            ).reshape(batch_size, block_size)

            values = J_chunk * r[row_chunk, None]
            columns = (
                block_chunk[:, None] * block_size
                + local_ids[None, :]
            )

            return output_array.at[columns.reshape(-1)].add(
                values.reshape(-1)
            )

        output = jax.lax.fori_loop(
            0,
            n_full_batches,
            body,
            output,
        )

        if remainder:
            membership_start = n_full_batches * batch_size
            scalar_start = membership_start * block_size
            row_tail = row_ids[membership_start:]
            block_tail = block_ids[membership_start:]
            J_tail = J_data[scalar_start:].reshape(remainder, block_size)
            values = J_tail * r[row_tail, None]
            columns = (
                block_tail[:, None] * block_size
                + local_ids[None, :]
            )
            output = output.at[columns.reshape(-1)].add(
                values.reshape(-1)
            )

        return output

    return assemble
