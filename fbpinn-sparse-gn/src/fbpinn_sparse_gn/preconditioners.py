"""Preconditioners for block-sparse FBPINN Gauss--Newton systems.

All variants are additive Schwarz methods on the Cartesian block graph: for a
family of patches ``P_alpha`` of subdomain indices with restriction ``E_alpha``,

    ``M_AS^{-1} r = sum_alpha E_alpha^T A_alpha^{-1} E_alpha r``,
    ``A_alpha = E_alpha G_mu E_alpha^T``.

Each local matrix ``A_alpha`` is SPD and admits a dense Cholesky factorisation;
the factors are computed once per Gauss--Newton step and reused by every PCG
iteration.  The patch family is what distinguishes the variants:

``block_jacobi``
    ``P_alpha = {alpha}`` -- one dense local solve per parameter block.
``cross`` / ``king``
    Overlapping patches centred at every subdomain,
    ``{beta : ||a_beta - a_alpha||_1 <= 1}`` and
    ``{beta : ||a_beta - a_alpha||_inf <= 1}`` respectively.
``block_schwarz``
    Non-overlapping tiled Schwarz (enlarged block Jacobi).  By default a
    two-dimensional grid is partitioned into disjoint 3 x 3 tiles, so every
    global parameter block belongs to exactly one local solve.

The tiled method is deliberately separate from the overlapping king method: it
captures all couplings inside a tile, ignores couplings between tiles in the
preconditioner, and avoids the nine-fold patch duplication of one-ring king
Schwarz in two dimensions.

Richer patches reduce the PCG iteration count but cost both time and retained
factor memory -- see :func:`estimate_additive_schwarz_factor_storage` and
:func:`estimate_block_schwarz_factor_storage` before choosing one.
"""

from __future__ import annotations

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from .gramian import make_block_gramian_matvec
from .krylov import pcg_instrumented

__all__ = [
    "normalize_preconditioner_type",
    "normalize_schwarz_preconditioner_mode",
    "build_graph_patches",
    "build_additive_schwarz_data",
    "build_block_schwarz_tiles",
    "build_block_schwarz_data",
    "add_batched_schwarz_arrays",
    "build_schwarz_cholesky_factors_from_patch_arrays",
    "build_additive_schwarz_cholesky_factors",
    "build_schwarz_cholesky_factors_batched_once",
    "extract_diag_blocks_from_indices",
    "build_block_cholesky_preconditioner_from_indices",
    "apply_block_cholesky_preconditioner",
    "apply_additive_schwarz_preconditioner",
    "apply_additive_schwarz_preconditioner_batched",
    "apply_block_schwarz_preconditioner",
    "make_block_schwarz_solve_stage",
    "estimate_block_schwarz_factor_storage",
    "estimate_additive_schwarz_factor_storage",
]


# ======================================================================
# Option normalisation
# ======================================================================


def normalize_preconditioner_type(preconditioner_type):
    """Return the canonical preconditioner name."""
    preconditioner_type = str(preconditioner_type).strip().lower()

    if preconditioner_type in ("none", "identity", "no", "off"):
        return "none"

    if preconditioner_type in ("block_jacobi", "jacobi", "block"):
        return "block_jacobi"

    if preconditioner_type in (
        "block_schwarz",
        "tiled_schwarz",
        "tile_schwarz",
        "tiled_block_jacobi",
        "tile",
    ):
        return "block_schwarz"

    if preconditioner_type in ("cross", "axis", "axis_neighbors"):
        return "cross"

    if preconditioner_type in ("king", "box", "full", "cube"):
        return "king"

    raise ValueError(
        "preconditioner_type must be 'none', 'block_jacobi', "
        "'block_schwarz', 'cross', or 'king'."
    )


def normalize_schwarz_preconditioner_mode(mode):
    """Normalize overlapping-Schwarz factorization/application modes.

    ``full_batch``
        Assemble and factor all patches at once, then reuse the factors.
    ``factor_once_batched``
        Assemble/factor patches in static-size batches once per GN solve,
        retain the factors, and reuse them in every PCG iteration.
    ``streaming_batched``
        Legacy minimum-memory mode that refactorizes patch batches every time
        the preconditioner is applied.

    The historical name ``batched`` is kept as an alias for the legacy
    streaming behavior so existing experiments do not silently increase
    retained memory.
    """
    mode = str(mode).strip().lower()

    if mode in ("full", "full_batch", "fully_batched", "all", "eager"):
        return "full_batch"

    if mode in (
        "factor_once_batched",
        "retained_batched",
        "batched_once",
        "factor_batched_once",
        "retained",
    ):
        return "factor_once_batched"

    if mode in (
        "batched",
        "patch_batched",
        "patch_batch",
        "chunked",
        "chunks",
        "streaming",
        "streaming_batched",
        "refactor_batched",
    ):
        return "streaming_batched"

    raise ValueError(
        "schwarz_preconditioner_mode must be 'full_batch', "
        "'factor_once_batched', or 'streaming_batched'."
    )


def _as_positive_int_tuple(values, *, name):
    values = tuple(int(v) for v in values)
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"{name} must contain positive integers; got {values!r}.")
    return values


def _normalize_tile_shape(n_dom, tile_shape):
    n_dom = _as_positive_int_tuple(n_dom, name="n_dom")
    dim = len(n_dom)

    if np.isscalar(tile_shape):
        tile_shape = (int(tile_shape),) * dim
    else:
        tile_shape = tuple(int(v) for v in tile_shape)

    if len(tile_shape) != dim:
        raise ValueError(
            f"tile_shape must have {dim} entries for n_dom={n_dom}; "
            f"got {tile_shape}."
        )
    if any(v <= 0 for v in tile_shape):
        raise ValueError(f"tile_shape entries must be positive; got {tile_shape}.")

    return n_dom, tile_shape


def _validate_recipe_grid(n_dom, recipe):
    """Validate the structural contract between a grid and a Gramian recipe."""
    n_dom = _as_positive_int_tuple(n_dom, name="n_dom")

    if not hasattr(recipe, "shape") or not hasattr(recipe, "block_size"):
        raise TypeError("recipe must expose 'shape' and 'block_size'.")

    shape = tuple(int(v) for v in recipe.shape)
    bs = int(recipe.block_size)
    if len(shape) != 2 or shape[0] != shape[1] or bs <= 0:
        raise ValueError(
            f"recipe must describe a square matrix with positive block_size; "
            f"got shape={shape}, block_size={bs}."
        )
    if shape[0] % bs != 0:
        raise ValueError(
            f"recipe dimension {shape[0]} is not divisible by block_size={bs}."
        )

    m_recipe = shape[0] // bs
    m_grid = int(np.prod(n_dom))
    if m_grid != m_recipe:
        raise ValueError(
            f"prod(n_dom)={m_grid} does not match K={m_recipe} from recipe."
        )

    return n_dom, m_recipe, bs


# ======================================================================
# Patch construction on the Cartesian block graph
# ======================================================================


def build_graph_patches(n_dom, patch_type="king", patch_radius=1):
    """Build overlapping graph patches centred at every subdomain.

    This function is used by block Jacobi, cross Schwarz, and king Schwarz.
    ``block_schwarz`` is intentionally not handled here because it uses disjoint
    tiles built by :func:`build_block_schwarz_tiles`.
    """
    patch_type = normalize_preconditioner_type(patch_type)

    if patch_type == "block_schwarz":
        raise ValueError(
            "block_schwarz uses disjoint tiles; call build_block_schwarz_tiles()."
        )
    if patch_type == "block_jacobi":
        patch_type = "block"

    n_dom = _as_positive_int_tuple(n_dom, name="n_dom")
    dim = len(n_dom)
    m = int(np.prod(n_dom))
    radius = int(patch_radius)

    if radius < 0:
        raise ValueError("patch_radius must be nonnegative.")

    if patch_type == "none":
        patch_type = "block"

    if patch_type == "block":
        offsets = [tuple([0] * dim)]
    elif patch_type == "cross":
        offsets = [
            offset
            for offset in product(range(-radius, radius + 1), repeat=dim)
            if sum(abs(x) for x in offset) <= radius
        ]
    elif patch_type == "king":
        offsets = list(product(range(-radius, radius + 1), repeat=dim))
    else:
        raise ValueError("patch_type must be 'block', 'cross', or 'king'.")

    zero_offset = tuple([0] * dim)
    offsets = sorted(
        offsets,
        key=lambda off: (off != zero_offset, sum(abs(x) for x in off), off),
    )

    max_patch = len(offsets)
    patch_ids = -np.ones((m, max_patch), dtype=np.int32)
    patch_mask = np.zeros((m, max_patch), dtype=bool)

    for block_id in range(m):
        multi_index = np.unravel_index(block_id, n_dom)
        cursor = 0

        for offset in offsets:
            neighbor = tuple(
                multi_index[d] + offset[d]
                for d in range(dim)
            )

            if all(0 <= neighbor[d] < n_dom[d] for d in range(dim)):
                patch_ids[block_id, cursor] = np.ravel_multi_index(
                    neighbor,
                    n_dom,
                )
                patch_mask[block_id, cursor] = True
                cursor += 1

    return patch_ids, patch_mask


def build_block_schwarz_tiles(n_dom, tile_shape=3):
    """Partition a tensor-product block grid into disjoint tiles.

    Parameters
    ----------
    n_dom:
        Number of subdomains in each coordinate direction.
    tile_shape:
        Scalar or tuple specifying the tile width in each direction.  The
        default ``3`` gives 3 x 3 tiles in two dimensions.  Boundary tiles are
        smaller and are padded to ``prod(tile_shape)`` entries.

    Returns
    -------
    tile_ids, tile_mask:
        NumPy arrays with shape ``(num_tiles, prod(tile_shape))``.  Every global
        block id occurs exactly once at a location where ``tile_mask`` is true.
    """
    n_dom, tile_shape = _normalize_tile_shape(n_dom, tile_shape)
    max_patch = int(np.prod(tile_shape))

    starts_per_axis = [range(0, n, width) for n, width in zip(n_dom, tile_shape)]
    tile_starts = list(product(*starts_per_axis))

    tile_ids = -np.ones((len(tile_starts), max_patch), dtype=np.int32)
    tile_mask = np.zeros((len(tile_starts), max_patch), dtype=bool)
    local_offsets = list(product(*(range(width) for width in tile_shape)))

    for tile_index, start in enumerate(tile_starts):
        cursor = 0
        for local_offset in local_offsets:
            coordinate = tuple(
                start[d] + local_offset[d]
                for d in range(len(n_dom))
            )
            if all(coordinate[d] < n_dom[d] for d in range(len(n_dom))):
                tile_ids[tile_index, cursor] = np.ravel_multi_index(
                    coordinate,
                    n_dom,
                )
                tile_mask[tile_index, cursor] = True
                cursor += 1

    valid_ids = tile_ids[tile_mask]
    m = int(np.prod(n_dom))
    if valid_ids.size != m:
        raise RuntimeError(
            f"Tiling covers {valid_ids.size} blocks, but the grid contains {m}."
        )

    counts = np.bincount(valid_ids, minlength=m)
    if counts.shape[0] != m or np.any(counts != 1):
        bad = np.flatnonzero(counts != 1)
        raise RuntimeError(
            "Block-Schwarz tiles must form a disjoint partition; "
            f"bad block ids include {bad[:10].tolist()}."
        )

    return tile_ids, tile_mask


# ======================================================================
# Patch -> Gramian block-pair lookup metadata
# ======================================================================


def _build_patch_pair_metadata(patch_ids_np, patch_mask_np, recipe):
    """Build gather/transpose metadata for arbitrary fixed patch arrays."""
    patch_ids_np = np.asarray(patch_ids_np, dtype=np.int32)
    patch_mask_np = np.asarray(patch_mask_np, dtype=bool)

    if patch_ids_np.ndim != 2 or patch_mask_np.shape != patch_ids_np.shape:
        raise ValueError(
            "patch_ids and patch_mask must have identical two-dimensional shapes."
        )

    block_a_np = np.asarray(jax.device_get(recipe.block_rows), dtype=np.int32)
    block_b_np = np.asarray(jax.device_get(recipe.block_cols), dtype=np.int32)

    if block_a_np.shape != block_b_np.shape:
        raise ValueError(
            "recipe.block_rows and recipe.block_cols must have equal shape."
        )
    if block_a_np.ndim != 1:
        raise ValueError("recipe block-pair arrays must be one-dimensional.")
    if np.any(block_a_np > block_b_np):
        raise ValueError("The Schwarz lookup expects upper-triangular block pairs.")

    matrix_blocks = int(recipe.shape[0]) // int(recipe.block_size)
    if (
        np.any(block_a_np < 0)
        or np.any(block_b_np < 0)
        or np.any(block_a_np >= matrix_blocks)
        or np.any(block_b_np >= matrix_blocks)
    ):
        raise ValueError(
            f"recipe block ids must lie in [0, {matrix_blocks}); "
            "found an out-of-range entry."
        )

    pair_to_idx = {
        (int(a), int(b)): int(k)
        for k, (a, b) in enumerate(zip(block_a_np, block_b_np))
    }
    if len(pair_to_idx) != int(block_a_np.size):
        raise ValueError("recipe contains duplicate upper-triangular block pairs.")

    n_patches, patch_width = patch_ids_np.shape
    patch_pair_idx = np.zeros((n_patches, patch_width, patch_width), dtype=np.int32)
    patch_pair_transpose = np.zeros(
        (n_patches, patch_width, patch_width),
        dtype=bool,
    )
    patch_pair_mask = np.zeros((n_patches, patch_width, patch_width), dtype=bool)

    for patch in range(n_patches):
        for p in range(patch_width):
            if not patch_mask_np[patch, p]:
                continue
            i = int(patch_ids_np[patch, p])

            for q in range(patch_width):
                if not patch_mask_np[patch, q]:
                    continue
                j = int(patch_ids_np[patch, q])

                a = min(i, j)
                b = max(i, j)
                pair_idx = pair_to_idx.get((a, b), -1)

                if pair_idx >= 0:
                    patch_pair_idx[patch, p, q] = pair_idx
                    patch_pair_transpose[patch, p, q] = i > j
                    patch_pair_mask[patch, p, q] = True
                elif i == j:
                    raise ValueError(
                        f"Missing diagonal Gramian block ({i}, {i}) in recipe."
                    )

    return patch_pair_idx, patch_pair_transpose, patch_pair_mask


def _package_patch_data(
    *,
    patch_type,
    patch_ids_np,
    patch_mask_np,
    patch_pair_idx,
    patch_pair_transpose,
    patch_pair_mask,
    **metadata,
):
    out = {
        "patch_type": patch_type,
        "patch_ids": jnp.asarray(np.clip(patch_ids_np, 0, None), dtype=jnp.int32),
        "patch_mask": jnp.asarray(patch_mask_np, dtype=bool),
        "patch_pair_idx": jnp.asarray(patch_pair_idx, dtype=jnp.int32),
        "patch_pair_transpose": jnp.asarray(patch_pair_transpose, dtype=bool),
        "patch_pair_mask": jnp.asarray(patch_pair_mask, dtype=bool),
        "num_patches": int(patch_ids_np.shape[0]),
        "max_patch_blocks": int(patch_ids_np.shape[1]),
        "patch_sizes": jnp.asarray(patch_mask_np.sum(axis=1), dtype=jnp.int32),
    }
    out.update(metadata)
    return out


def build_additive_schwarz_data(
    n_dom,
    recipe,
    *,
    patch_type="king",
    patch_radius=1,
):
    """Prepare metadata for overlapping block Jacobi/cross/king Schwarz."""
    n_dom, _, _ = _validate_recipe_grid(n_dom, recipe)
    patch_type = normalize_preconditioner_type(patch_type)

    if patch_type == "block_schwarz":
        raise ValueError(
            "Use build_block_schwarz_data() for the non-overlapping tiled method."
        )
    if patch_type == "block_jacobi":
        patch_type = "block"

    patch_ids_np, patch_mask_np = build_graph_patches(
        n_dom=n_dom,
        patch_type=patch_type,
        patch_radius=patch_radius,
    )
    pair_idx, pair_transpose, pair_mask = _build_patch_pair_metadata(
        patch_ids_np,
        patch_mask_np,
        recipe,
    )

    return _package_patch_data(
        patch_type=patch_type,
        patch_ids_np=patch_ids_np,
        patch_mask_np=patch_mask_np,
        patch_pair_idx=pair_idx,
        patch_pair_transpose=pair_transpose,
        patch_pair_mask=pair_mask,
        patch_radius=int(patch_radius),
        is_disjoint=False,
    )


def build_block_schwarz_data(n_dom, recipe, *, tile_shape=3):
    """Prepare metadata for non-overlapping tiled block Schwarz."""
    n_dom, m, _ = _validate_recipe_grid(n_dom, recipe)
    n_dom, tile_shape = _normalize_tile_shape(n_dom, tile_shape)

    tile_ids_np, tile_mask_np = build_block_schwarz_tiles(
        n_dom=n_dom,
        tile_shape=tile_shape,
    )
    pair_idx, pair_transpose, pair_mask = _build_patch_pair_metadata(
        tile_ids_np,
        tile_mask_np,
        recipe,
    )

    valid_ids = tile_ids_np[tile_mask_np]
    if valid_ids.size != m or np.unique(valid_ids).size != m:
        raise RuntimeError("Block-Schwarz tile metadata is not a valid partition.")

    return _package_patch_data(
        patch_type="block_schwarz",
        patch_ids_np=tile_ids_np,
        patch_mask_np=tile_mask_np,
        patch_pair_idx=pair_idx,
        patch_pair_transpose=pair_transpose,
        patch_pair_mask=pair_mask,
        tile_shape=tuple(tile_shape),
        n_dom=tuple(n_dom),
        is_disjoint=True,
    )


def _pad_np_first_axis(array, padded_size, pad_value):
    array = np.asarray(jax.device_get(array))
    pad_amount = int(padded_size) - int(array.shape[0])

    if pad_amount < 0:
        raise ValueError("padded_size must be at least the original first-axis size.")

    pad_width = [(0, pad_amount)] + [(0, 0)] * (array.ndim - 1)
    return np.pad(array, pad_width, mode="constant", constant_values=pad_value)


def add_batched_schwarz_arrays(schwarz_data, batch_size):
    """Pad patch metadata for static-shape factorization batches."""
    batch_size = int(batch_size)

    if batch_size <= 0:
        raise ValueError("schwarz_batch_size must be positive.")

    n_patches = int(schwarz_data["patch_ids"].shape[0])
    if n_patches <= 0:
        raise ValueError("Schwarz metadata must contain at least one patch.")

    # Avoid padding a small tile set to an unnecessarily large user-supplied
    # batch.  This matters for tiled Schwarz, where K/9 patches may be much
    # fewer than the batch size used for fully overlapping king patches.
    batch_size = min(batch_size, n_patches)
    num_batches = int(np.ceil(n_patches / batch_size))
    padded_size = int(num_batches * batch_size)

    out = dict(schwarz_data)
    # Preserve the legacy key expected by existing solver code.
    out["factorization_mode"] = "factor_once_batched"
    out["batch_size"] = batch_size
    out["num_batches"] = num_batches
    out["num_patches"] = n_patches
    out["num_patches_padded"] = padded_size

    out["patch_ids_padded"] = jnp.asarray(
        _pad_np_first_axis(schwarz_data["patch_ids"], padded_size, 0),
        dtype=jnp.int32,
    )
    out["patch_mask_padded"] = jnp.asarray(
        _pad_np_first_axis(schwarz_data["patch_mask"], padded_size, False),
        dtype=bool,
    )
    out["patch_pair_idx_padded"] = jnp.asarray(
        _pad_np_first_axis(schwarz_data["patch_pair_idx"], padded_size, 0),
        dtype=jnp.int32,
    )
    out["patch_pair_transpose_padded"] = jnp.asarray(
        _pad_np_first_axis(
            schwarz_data["patch_pair_transpose"],
            padded_size,
            False,
        ),
        dtype=bool,
    )
    out["patch_pair_mask_padded"] = jnp.asarray(
        _pad_np_first_axis(schwarz_data["patch_pair_mask"], padded_size, False),
        dtype=bool,
    )

    return out


# ======================================================================
# Local Cholesky factorisation
# ======================================================================


def _normalize_factor_dtype(factor_dtype):
    if factor_dtype is None:
        return None, "matrix"

    if isinstance(factor_dtype, str):
        name = factor_dtype.strip().lower()
        if name in ("matrix", "same", "input", "default"):
            return None, "matrix"
        if name in ("float32", "fp32", "single"):
            return jnp.float32, "float32"
        if name in ("float64", "fp64", "double"):
            return jnp.float64, "float64"
        raise ValueError(
            "factor_dtype must be 'matrix', 'float32', or 'float64'."
        )

    dtype = jnp.dtype(factor_dtype)
    if dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        raise ValueError(f"Unsupported factor_dtype={dtype}; use float32 or float64.")
    return dtype, str(dtype)


def _stabilize_local_spd_matrices(
    A_loc,
    dof_mask,
    *,
    jitter,
    relative_jitter,
):
    """Add local jitter and identity rows for padded degrees of freedom."""
    dtype = A_loc.dtype
    valid = dof_mask.astype(dtype)
    diagonal = jnp.diagonal(A_loc, axis1=-2, axis2=-1)

    if relative_jitter:
        counts = jnp.maximum(jnp.sum(valid, axis=1), jnp.asarray(1.0, dtype=dtype))
        scales = jnp.sum(jnp.abs(diagonal) * valid, axis=1) / counts
        scales = jnp.where(scales > 0, scales, jnp.asarray(1.0, dtype=dtype))
    else:
        scales = jnp.ones((A_loc.shape[0],), dtype=dtype)

    shift = jnp.asarray(jitter, dtype=dtype) * scales
    diagonal_addition = valid * shift[:, None] + (1.0 - valid)
    eye = jnp.eye(A_loc.shape[-1], dtype=dtype)

    return A_loc + diagonal_addition[:, :, None] * eye[None, :, :]


def build_schwarz_cholesky_factors_from_patch_arrays(
    blocks_mu,
    patch_mask,
    patch_pair_idx,
    patch_pair_transpose,
    patch_pair_mask,
    block_size,
    jitter=1.0e-10,
    *,
    relative_jitter=False,
    factor_dtype=None,
):
    """Assemble and factor a batch of local principal submatrices.

    ``relative_jitter=True`` scales the supplied jitter by the mean absolute
    valid diagonal of each local matrix.  This is the recommended choice when
    factors are stored in float32.
    """
    bs = int(block_size)
    resolved_dtype, _ = _normalize_factor_dtype(factor_dtype)
    blocks_for_factor = (
        blocks_mu
        if resolved_dtype is None
        else blocks_mu.astype(resolved_dtype)
    )

    batch_count = int(patch_mask.shape[0])
    patch_width = int(patch_mask.shape[1])
    nloc = patch_width * bs

    # Gather the Gramian blocks of every (p, q) pair inside every patch.
    # Only the upper triangle is stored, so pairs with p > q are transposed.
    gathered = blocks_for_factor[patch_pair_idx]
    gathered_t = jnp.swapaxes(gathered, -1, -2)
    oriented = jnp.where(
        patch_pair_transpose[:, :, :, None, None],
        gathered_t,
        gathered,
    )

    # Fold orientation and sparsity masking into one selection so XLA has a
    # better chance of avoiding an additional full-size masked temporary.
    oriented = jnp.where(
        patch_pair_mask[:, :, :, None, None],
        oriented,
        jnp.zeros((), dtype=oriented.dtype),
    )

    # (patch, p, q, i, j) -> (patch, p*n + i, q*n + j): the dense local matrix.
    A_loc = oriented.transpose(0, 1, 3, 2, 4).reshape(
        (batch_count, nloc, nloc)
    )
    dof_mask = jnp.repeat(patch_mask, bs, axis=1)
    A_loc = _stabilize_local_spd_matrices(
        A_loc,
        dof_mask,
        jitter=jitter,
        relative_jitter=relative_jitter,
    )

    return jnp.linalg.cholesky(A_loc)


def build_additive_schwarz_cholesky_factors(
    blocks_mu,
    schwarz_data,
    m,
    block_size,
    jitter=1.0e-10,
    *,
    relative_jitter=False,
    factor_dtype=None,
):
    """Factor all overlapping Schwarz patches in one batch."""
    expected = int(schwarz_data["patch_ids"].shape[0])
    if int(m) != expected:
        raise ValueError(f"m={m} but Schwarz metadata contains {expected} patches.")

    return build_schwarz_cholesky_factors_from_patch_arrays(
        blocks_mu=blocks_mu,
        patch_mask=schwarz_data["patch_mask"],
        patch_pair_idx=schwarz_data["patch_pair_idx"],
        patch_pair_transpose=schwarz_data["patch_pair_transpose"],
        patch_pair_mask=schwarz_data["patch_pair_mask"],
        block_size=block_size,
        jitter=jitter,
        relative_jitter=relative_jitter,
        factor_dtype=factor_dtype,
    )


def build_schwarz_cholesky_factors_batched_once(
    blocks_mu,
    schwarz_data,
    block_size,
    jitter=1.0e-10,
    *,
    relative_jitter=False,
    factor_dtype=None,
):
    """Factor patches once in batches and retain all Cholesky factors.

    This is the memory-aware hybrid suggested by the code review: only one
    batch of assembly temporaries is live at a time, while PCG applications use
    retained factors and do not refactorize the same local matrices.
    """
    required = (
        "patch_mask_padded",
        "patch_pair_idx_padded",
        "patch_pair_transpose_padded",
        "patch_pair_mask_padded",
        "batch_size",
        "num_batches",
        "num_patches",
        "num_patches_padded",
    )
    missing = [key for key in required if key not in schwarz_data]
    if missing:
        raise ValueError(
            "Batched factor metadata is missing keys "
            f"{missing}; call add_batched_schwarz_arrays() first."
        )

    bs = int(block_size)
    batch_size = int(schwarz_data["batch_size"])
    num_batches = int(schwarz_data["num_batches"])
    num_patches = int(schwarz_data["num_patches"])
    padded_size = int(schwarz_data["num_patches_padded"])
    patch_width = int(schwarz_data["patch_mask_padded"].shape[1])
    nloc = patch_width * bs

    resolved_dtype, _ = _normalize_factor_dtype(factor_dtype)
    output_dtype = blocks_mu.dtype if resolved_dtype is None else resolved_dtype
    factors0 = jnp.zeros((padded_size, nloc, nloc), dtype=output_dtype)

    patch_mask_all = schwarz_data["patch_mask_padded"]
    pair_idx_all = schwarz_data["patch_pair_idx_padded"]
    pair_transpose_all = schwarz_data["patch_pair_transpose_padded"]
    pair_mask_all = schwarz_data["patch_pair_mask_padded"]

    def body(batch_id, factors):
        start = batch_id * batch_size
        patch_mask_b = jax.lax.dynamic_slice(
            patch_mask_all,
            (start, 0),
            (batch_size, patch_width),
        )
        pair_idx_b = jax.lax.dynamic_slice(
            pair_idx_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )
        pair_transpose_b = jax.lax.dynamic_slice(
            pair_transpose_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )
        pair_mask_b = jax.lax.dynamic_slice(
            pair_mask_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )

        factors_b = build_schwarz_cholesky_factors_from_patch_arrays(
            blocks_mu=blocks_mu,
            patch_mask=patch_mask_b,
            patch_pair_idx=pair_idx_b,
            patch_pair_transpose=pair_transpose_b,
            patch_pair_mask=pair_mask_b,
            block_size=bs,
            jitter=jitter,
            relative_jitter=relative_jitter,
            factor_dtype=factor_dtype,
        )
        return jax.lax.dynamic_update_slice(factors, factors_b, (start, 0, 0))

    factors = jax.lax.fori_loop(0, num_batches, body, factors0)
    return factors[:num_patches]


def extract_diag_blocks_from_indices(
    blocks_mu,
    diag_pair_idx,
    diag_block_ids,
    m,
    block_size,
):
    bs = int(block_size)
    diag_blocks = blocks_mu[diag_pair_idx]

    D = jnp.zeros((m, bs, bs), dtype=blocks_mu.dtype)
    return D.at[diag_block_ids].set(diag_blocks)


def build_block_cholesky_preconditioner_from_indices(
    blocks_mu,
    diag_pair_idx,
    diag_block_ids,
    m,
    block_size,
    jitter=1.0e-10,
    *,
    relative_jitter=False,
    factor_dtype=None,
):
    """Build dense block-Jacobi Cholesky factors."""
    bs = int(block_size)
    resolved_dtype, _ = _normalize_factor_dtype(factor_dtype)

    D = extract_diag_blocks_from_indices(
        blocks_mu=blocks_mu,
        diag_pair_idx=diag_pair_idx,
        diag_block_ids=diag_block_ids,
        m=m,
        block_size=bs,
    )
    if resolved_dtype is not None:
        D = D.astype(resolved_dtype)

    dof_mask = jnp.ones((int(m), bs), dtype=bool)
    D = _stabilize_local_spd_matrices(
        D,
        dof_mask,
        jitter=jitter,
        relative_jitter=relative_jitter,
    )
    return jnp.linalg.cholesky(D)


def _batched_cholesky_solve(L, rhs):
    """Apply a batch of Cholesky inverses to vector right-hand sides."""
    return jax.vmap(
        lambda Lk, rk: jax.scipy.linalg.cho_solve((Lk, True), rk)
    )(L, rhs)


# ======================================================================
# Preconditioner application
# ======================================================================


def apply_block_cholesky_preconditioner(L, r):
    """Apply a dense block-Jacobi inverse, with optional mixed precision."""
    m_local, bs, _ = L.shape
    R = r.reshape((m_local, bs)).astype(L.dtype)
    Z = _batched_cholesky_solve(L, R)
    return Z.astype(r.dtype).reshape((m_local * bs,))


def apply_additive_schwarz_preconditioner(
    L,
    schwarz_data,
    r,
    m,
    block_size,
):
    """Apply overlapping additive Schwarz from retained local factors."""
    bs = int(block_size)
    patch_ids = schwarz_data["patch_ids"]
    patch_mask = schwarz_data["patch_mask"]
    n_patches = int(patch_ids.shape[0])
    patch_width = int(patch_ids.shape[1])
    nloc = patch_width * bs

    if n_patches != int(m):
        raise ValueError(
            f"Overlapping Schwarz expects one patch per block: {n_patches} != {m}."
        )

    # Restrict: E_alpha r, with padded patch slots masked to zero.
    R = r.reshape((m, bs))
    r_loc_blocks = R[patch_ids] * patch_mask[:, :, None].astype(R.dtype)
    r_loc = r_loc_blocks.reshape((n_patches, nloc)).astype(L.dtype)

    z_loc = _batched_cholesky_solve(L, r_loc).astype(r.dtype)
    z_loc_blocks = z_loc.reshape((n_patches, patch_width, bs))
    z_loc_blocks = z_loc_blocks * patch_mask[:, :, None].astype(z_loc_blocks.dtype)

    # Prolongate and sum: z = sum_alpha E_alpha^T A_alpha^{-1} E_alpha r.
    z = jnp.zeros_like(R)
    z = z.at[patch_ids].add(z_loc_blocks)

    return z.reshape((m * bs,))


def apply_block_schwarz_preconditioner(
    L,
    block_schwarz_data,
    r,
    m,
    block_size,
):
    """Apply the non-overlapping tiled block-Schwarz inverse.

    A scatter-add is used rather than indexed assignment because padded entries
    reuse index zero.  Their corrections are masked to exact zero, while every
    valid block occurs in exactly one tile.
    """
    if not bool(block_schwarz_data.get("is_disjoint", False)):
        raise ValueError("block_schwarz_data must describe disjoint tiles.")

    bs = int(block_size)
    tile_ids = block_schwarz_data["patch_ids"]
    tile_mask = block_schwarz_data["patch_mask"]
    n_tiles = int(tile_ids.shape[0])
    patch_width = int(tile_ids.shape[1])
    nloc = patch_width * bs

    R = r.reshape((m, bs))
    r_tiles = R[tile_ids] * tile_mask[:, :, None].astype(R.dtype)
    r_tiles = r_tiles.reshape((n_tiles, nloc)).astype(L.dtype)

    z_tiles = _batched_cholesky_solve(L, r_tiles).astype(r.dtype)
    z_tile_blocks = z_tiles.reshape((n_tiles, patch_width, bs))
    z_tile_blocks = z_tile_blocks * tile_mask[:, :, None].astype(z_tile_blocks.dtype)

    z = jnp.zeros_like(R)
    z = z.at[tile_ids].add(z_tile_blocks)
    return z.reshape((m * bs,))


def apply_additive_schwarz_preconditioner_batched(
    blocks_mu,
    schwarz_data,
    r,
    m,
    block_size,
    jitter=1.0e-10,
    *,
    relative_jitter=False,
    factor_dtype=None,
):
    """Legacy streaming Schwarz application.

    Warning
    -------
    This memory-minimal path rebuilds and refactorizes each patch batch on every
    application of the preconditioner.  Inside PCG that can repeat the same local
    Cholesky work many times.  Prefer retained factors or
    :func:`build_schwarz_cholesky_factors_batched_once` whenever they fit.
    """
    bs = int(block_size)

    patch_ids_all = schwarz_data["patch_ids_padded"]
    patch_mask_all = schwarz_data["patch_mask_padded"]
    patch_pair_idx_all = schwarz_data["patch_pair_idx_padded"]
    patch_pair_transpose_all = schwarz_data["patch_pair_transpose_padded"]
    patch_pair_mask_all = schwarz_data["patch_pair_mask_padded"]

    batch_size = int(schwarz_data["batch_size"])
    num_batches = int(schwarz_data["num_batches"])
    patch_width = int(patch_ids_all.shape[1])
    nloc = patch_width * bs

    R = r.reshape((m, bs))
    z0 = jnp.zeros_like(R)

    def body_fun(batch_id, z):
        start = batch_id * batch_size
        patch_ids_b = jax.lax.dynamic_slice(
            patch_ids_all,
            (start, 0),
            (batch_size, patch_width),
        )
        patch_mask_b = jax.lax.dynamic_slice(
            patch_mask_all,
            (start, 0),
            (batch_size, patch_width),
        )
        patch_pair_idx_b = jax.lax.dynamic_slice(
            patch_pair_idx_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )
        patch_pair_transpose_b = jax.lax.dynamic_slice(
            patch_pair_transpose_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )
        patch_pair_mask_b = jax.lax.dynamic_slice(
            patch_pair_mask_all,
            (start, 0, 0),
            (batch_size, patch_width, patch_width),
        )

        L_b = build_schwarz_cholesky_factors_from_patch_arrays(
            blocks_mu=blocks_mu,
            patch_mask=patch_mask_b,
            patch_pair_idx=patch_pair_idx_b,
            patch_pair_transpose=patch_pair_transpose_b,
            patch_pair_mask=patch_pair_mask_b,
            block_size=bs,
            jitter=jitter,
            relative_jitter=relative_jitter,
            factor_dtype=factor_dtype,
        )

        r_loc_blocks = R[patch_ids_b] * patch_mask_b[:, :, None].astype(R.dtype)
        r_loc = r_loc_blocks.reshape((batch_size, nloc)).astype(L_b.dtype)
        z_loc = _batched_cholesky_solve(L_b, r_loc).astype(r.dtype)
        z_loc_blocks = z_loc.reshape((batch_size, patch_width, bs))
        z_loc_blocks = z_loc_blocks * patch_mask_b[:, :, None].astype(
            z_loc_blocks.dtype
        )

        return z.at[patch_ids_b].add(z_loc_blocks)

    z = jax.lax.fori_loop(0, num_batches, body_fun, z0)
    return z.reshape((m * bs,))


# ======================================================================
# Tiled block-Schwarz PCG stage
# ======================================================================


def make_block_schwarz_solve_stage(
    recipe,
    n_dom,
    *,
    tile_shape=3,
    cg_tol=1.0e-5,
    cg_maxiter=500,
    precond_jitter=1.0e-6,
    relative_jitter=True,
    factor_dtype="float32",
    factor_batch_size=None,
):
    """Build a JIT-compiled PCG stage with tiled block Schwarz.

    The local tile factors are constructed once at the start of each call (one
    call corresponds to one Gauss--Newton linear solve) and then reused by every
    PCG iteration.  If ``factor_batch_size`` is supplied, factor construction is
    performed in static-size batches while the resulting factors are retained.
    """
    n_dom, m, bs = _validate_recipe_grid(n_dom, recipe)
    _, factor_dtype_name = _normalize_factor_dtype(factor_dtype)

    block_schwarz_data = build_block_schwarz_data(
        n_dom=n_dom,
        recipe=recipe,
        tile_shape=tile_shape,
    )

    if factor_batch_size is None:
        block_schwarz_data["factorization_mode"] = "factor_once_full_batch"
    else:
        block_schwarz_data = add_batched_schwarz_arrays(
            block_schwarz_data,
            int(factor_batch_size),
        )

    block_schwarz_data["factor_dtype"] = factor_dtype_name
    block_schwarz_data["relative_jitter"] = bool(relative_jitter)
    block_schwarz_data["precond_jitter"] = float(precond_jitter)

    block_matvec = make_block_gramian_matvec(recipe)

    @jax.jit
    def solve_block_schwarz_stage(jt_r, blocks_mu):
        if factor_batch_size is None:
            L_tiles = build_schwarz_cholesky_factors_from_patch_arrays(
                blocks_mu=blocks_mu,
                patch_mask=block_schwarz_data["patch_mask"],
                patch_pair_idx=block_schwarz_data["patch_pair_idx"],
                patch_pair_transpose=block_schwarz_data["patch_pair_transpose"],
                patch_pair_mask=block_schwarz_data["patch_pair_mask"],
                block_size=bs,
                jitter=precond_jitter,
                relative_jitter=relative_jitter,
                factor_dtype=factor_dtype,
            )
        else:
            L_tiles = build_schwarz_cholesky_factors_batched_once(
                blocks_mu=blocks_mu,
                schwarz_data=block_schwarz_data,
                block_size=bs,
                jitter=precond_jitter,
                relative_jitter=relative_jitter,
                factor_dtype=factor_dtype,
            )

        def A(v):
            return block_matvec(blocks_mu, v)

        def M(v):
            return apply_block_schwarz_preconditioner(
                L_tiles,
                block_schwarz_data,
                v,
                m=m,
                block_size=bs,
            )

        # Keep the public stage signature consistent with the existing
        # direct and iterative stages: the notebook passes J^T r and applies
        # the returned direction through its subtractive parameter update.
        return pcg_instrumented(
            A,
            jt_r,
            M,
            tol=cg_tol,
            maxiter=cg_maxiter,
        )

    return solve_block_schwarz_stage, block_schwarz_data


# ======================================================================
# Retained-factor storage estimates
# ======================================================================


def estimate_additive_schwarz_factor_storage(
    schwarz_data,
    block_size,
    *,
    factor_dtype="float32",
    matrix_dtype=None,
):
    """Estimate retained-factor storage for cross/king Schwarz patches."""
    bs = int(block_size)
    n_patches = int(schwarz_data["patch_ids"].shape[0])
    patch_width = int(schwarz_data["patch_ids"].shape[1])
    nloc = patch_width * bs
    resolved_dtype, dtype_name = _normalize_factor_dtype(factor_dtype)

    if resolved_dtype is None:
        if matrix_dtype is None:
            raise ValueError(
                "factor_dtype='matrix' requires matrix_dtype for an estimate."
            )
        resolved_dtype = jnp.dtype(matrix_dtype)
        dtype_name = str(resolved_dtype)

    itemsize = int(np.dtype(resolved_dtype).itemsize)
    entries = n_patches * nloc * nloc
    bytes_retained = entries * itemsize
    return {
        "factor_dtype": dtype_name,
        "num_patches": n_patches,
        "max_patch_blocks": patch_width,
        "local_dimension": nloc,
        "factor_entries": entries,
        "factor_bytes": bytes_retained,
        "factor_gib": bytes_retained / 2**30,
    }


def estimate_block_schwarz_factor_storage(
    block_schwarz_data,
    block_size,
    *,
    factor_dtype="float32",
    matrix_dtype=None,
):
    """Return retained dense-factor value storage for the tiled method."""
    bs = int(block_size)
    n_tiles = int(block_schwarz_data["patch_ids"].shape[0])
    patch_width = int(block_schwarz_data["patch_ids"].shape[1])
    nloc = patch_width * bs
    resolved_dtype, dtype_name = _normalize_factor_dtype(factor_dtype)

    if resolved_dtype is None:
        if matrix_dtype is None:
            raise ValueError(
                "factor_dtype='matrix' requires matrix_dtype for a storage estimate."
            )
        resolved_dtype = jnp.dtype(matrix_dtype)
        if resolved_dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
            raise ValueError(
                f"Unsupported matrix_dtype={resolved_dtype}; use float32 or float64."
            )
        dtype_name = str(resolved_dtype)

    itemsize = int(np.dtype(resolved_dtype).itemsize)
    entries = n_tiles * nloc * nloc
    bytes_retained = entries * itemsize

    return {
        "factor_dtype": dtype_name,
        "num_tiles": n_tiles,
        "max_patch_blocks": patch_width,
        "local_dimension": nloc,
        "factor_entries": entries,
        "factor_bytes": bytes_retained,
        "factor_gib": bytes_retained / 2**30,
    }
