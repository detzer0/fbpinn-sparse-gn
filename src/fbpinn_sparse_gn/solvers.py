"""Linear solvers for the damped block Gauss--Newton system.

Every Gauss--Newton iteration solves

    ``G_mu(theta) dtheta = J_R(theta)^T R(theta)``,
    ``G_mu = J_R^T J_R + mu I_P``,

with a sparsity pattern that is fixed across iterations and values that change
every iteration.  Two branches share that pattern:

``direct``
    Sparse Cholesky through NVIDIA cuDSS (via Spineax).  The upper-triangular
    CSR structure is analysed once; later iterations only refactorise.
    Preferable whenever the fill-in is affordable and high accuracy matters.

``iterative``
    PCG on the dense upper block-pair storage, with the Gramian-vector product
    of :func:`~fbpinn_sparse_gn.gramian.make_block_gramian_matvec` and one of the
    patch preconditioners of :mod:`fbpinn_sparse_gn.preconditioners`
    (``none``, ``block_jacobi``, ``cross``, ``king``, ``block_schwarz``).
    Avoids a global factorisation at the cost of iteration count and of storing
    the local Cholesky factors.
"""

from __future__ import annotations

import ctypes
import glob
import os
import site
import sysconfig

import jax
import jax.numpy as jnp

from .gramian import make_block_gramian_matvec
from .krylov import pcg_instrumented
from .preconditioners import (
    add_batched_schwarz_arrays,
    apply_additive_schwarz_preconditioner,
    apply_block_cholesky_preconditioner,
    build_additive_schwarz_cholesky_factors,
    build_additive_schwarz_data,
    build_block_cholesky_preconditioner_from_indices,
    build_schwarz_cholesky_factors_batched_once,
    make_block_schwarz_solve_stage,
    normalize_preconditioner_type,
    normalize_schwarz_preconditioner_mode,
)

__all__ = [
    "find_cudss_library",
    "normalize_linear_solver_method",
    "make_direct_solve_stage",
    "make_iterative_solve_stage",
    "pcg_instrumented",
]


def normalize_linear_solver_method(method):
    """Canonical linear-solver name: ``'direct'`` or ``'iterative'``."""
    method = str(method).lower()

    if method in ("direct", "cudss", "spineax"):
        return "direct"

    if method in ("iterative", "cg", "pcg"):
        return "iterative"

    raise ValueError("linear_solver_method must be 'direct' or 'iterative'.")


# ======================================================================
# Sparse direct solver (Spineax / cuDSS)
# ======================================================================


def find_cudss_library():
    """Locate ``libcudss.so`` inside the installed NVIDIA wheels.

    The pip wheel does not put cuDSS on the loader path, and its install
    location has moved between releases, so the library is found by searching
    site-packages rather than assumed.

    Outputs
    -------
    str or None
        Full path to the most specific ``libcudss.so*`` found, or ``None``.
    """
    roots = set()

    for key in ("purelib", "platlib"):
        path = sysconfig.get_paths().get(key)

        if path:
            roots.add(path)

    try:
        roots.update(site.getsitepackages())
    except AttributeError:  # pragma: no cover - virtualenv without the hook
        pass

    candidates = []

    for root in roots:
        nvidia = os.path.join(root, "nvidia")

        if os.path.isdir(nvidia):
            candidates.extend(
                glob.glob(os.path.join(nvidia, "**", "libcudss.so*"), recursive=True)
            )

    if not candidates:
        return None

    # Prefer a versioned soname (libcudss.so.1) over the bare symlink.
    candidates.sort(key=lambda path: (path.count(".so") and len(path)), reverse=True)

    return candidates[0]


def _preload_cudss():
    """Load libcudss with RTLD_GLOBAL so the Spineax extension can resolve it.

    Without this the extension import fails with an undefined-symbol or
    "cannot open shared object file" error, because the wheel's lib directory
    is not on LD_LIBRARY_PATH.
    """
    library = find_cudss_library()

    if library is None:
        return None

    try:
        ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
    except OSError:  # pragma: no cover - depends on the runtime
        return None

    return library


def _import_cudss_solver():
    """Import ``CuDSSSolver`` lazily, with an actionable error message.

    cuDSS and Spineax are optional dependencies.  Importing them at module
    import time would make the package fail to import wherever they are not
    installed, so the import happens the first time a direct stage is built.
    """
    _preload_cudss()

    try:
        from spineax.cudss.solver import CuDSSSolver
    except ImportError as error:  # pragma: no cover - depends on the runtime
        raise ImportError(
            "The sparse direct solver needs NVIDIA cuDSS and the Spineax "
            "interface, which are GPU-only optional dependencies.\n"
            "\n"
            "  pip install 'nvidia-cudss-cu12<1.0'\n"
            "  pip install --no-build-isolation "
            "git+https://github.com/johnviljoen/spineax.git@dev\n"
            "\n"
            "The cuDSS version matters: Spineax searches for libcudss.so.0, "
            ".12 or .13, so a cuDSS 1.x wheel (libcudss.so.1) makes its CMake "
            "configure step fail with\n"
            "  Could not find ENV_CUDSS_PATH using the following names: ...\n"
            "Either install cuDSS < 1.0, or pass the library explicitly:\n"
            "  CMAKE_ARGS=-DENV_CUDSS_PATH=/path/to/libcudss.so.1 pip install ...\n"
            "\n"
            "Use make_iterative_solve_stage() for a pure-JAX alternative."
        ) from error

    return CuDSSSolver


def make_direct_solve_stage(
    indptr_static,
    indices_static,
    *,
    device_id=0,
    mtype_id=3,
    mview_id=1,
):
    """Build a JIT-compiled direct linear solver stage using cuDSS.

    Creates a reusable direct solver for the sparse Gauss--Newton system

        ``G d = J_R^T r``,

    where ``G = J_R^T J_R + mu I`` is stored in CSR format with a fixed
    sparsity pattern.  The CSR row pointer and column index arrays are static
    across Gauss--Newton iterations, while the numerical values ``G_data``
    change at every iteration, so the symbolic analysis is paid once.

    Inputs
    ------
    indptr_static : ndarray
        CSR row pointer array of the fixed Gramian sparsity pattern.
    indices_static : ndarray
        CSR column index array of the fixed Gramian sparsity pattern.
    device_id : int, optional
        CUDA device ID used by cuDSS.
    mtype_id : int, optional
        Matrix type identifier passed to cuDSS.  For the damped Gauss--Newton
        matrix the intended choice is SPD (``3``).
    mview_id : int, optional
        Matrix view identifier passed to cuDSS.  Since the code stores the
        upper-triangular part of the symmetric Gramian, this should normally be
        set to the upper-triangular view (``1``).

    Outputs
    -------
    solve_direct_stage : callable
        JIT-compiled ``step_vec = solve_direct_stage(jt_r, G_data)``, where
        ``jt_r`` is ``J_R^T r`` and ``G_data`` holds the numerical CSR values of
        the damped Gramian.
    solver : CuDSSSolver
        The underlying cuDSS solver object.  Returning it keeps the object alive
        and allows diagnostics or reuse outside the JIT wrapper.
    """
    CuDSSSolver = _import_cudss_solver()

    solver = CuDSSSolver(
        indptr_static,
        indices_static,
        device_id,
        mtype_id,
        mview_id,
    )

    @jax.jit
    def solve_direct_stage(jt_r, G_data):
        step_vec, _ = solver(jt_r, G_data)

        return step_vec

    return solve_direct_stage, solver


# ======================================================================
# Iterative solver (PCG on dense upper block-pair storage)
# ======================================================================


def make_iterative_solve_stage(
    recipe,
    n_dom,
    *,
    preconditioner_type="none",
    cg_tol=1.0e-6,
    cg_maxiter=500,
    precond_jitter=1.0e-10,
    patch_radius=1,
    schwarz_preconditioner_mode="full_batch",
    schwarz_batch_size=16,
    schwarz_factor_dtype=None,
    schwarz_relative_jitter=False,
    block_schwarz_tile_shape=3,
):
    """Build a JIT PCG stage for dense upper block-pair Gramian storage.

    Inputs
    ------
    recipe : BlockGramianRecipe
        Block-pair pattern from
        :func:`~fbpinn_sparse_gn.gramian.prepare_block_gramian_recipe`.
    n_dom : sequence[int]
        Subdomains per coordinate direction; the patch preconditioners are
        defined on this Cartesian block graph.
    preconditioner_type : str, optional
        ``"none"``, ``"block_jacobi"``, ``"cross"``, ``"king"`` or
        ``"block_schwarz"``.
    cg_tol, cg_maxiter : optional
        ``eps_CG`` and ``m_max`` of the PCG stopping rule.
    precond_jitter : float, optional
        Jitter added to local patch matrices before the Cholesky factorisation.
    patch_radius : int, optional
        Radius of the cross/king patches.
    schwarz_preconditioner_mode : str, optional
        ``"full_batch"`` factorises all patches at once; ``"batched"`` builds
        them in static-size batches but still retains every factor.
    schwarz_batch_size : int, optional
        Patches per factorisation batch in batched mode.
    schwarz_factor_dtype : optional
        ``None`` keeps the matrix dtype; ``"float32"`` halves retained factor
        storage and pairs well with ``schwarz_relative_jitter=True``.
    schwarz_relative_jitter : bool, optional
        Scale the jitter by the mean absolute valid diagonal of each patch.
    block_schwarz_tile_shape : int or tuple, optional
        Tile shape of the non-overlapping tiled method.

    Outputs
    -------
    solve_iterative_stage : callable
        JIT-compiled ``(x, iterations, relative_residual, converged) =
        solve_iterative_stage(jt_r, blocks_mu)``.
    schwarz_data : dict or None
        Patch metadata, kept for diagnostics and storage estimates.

    Notes
    -----
    Local factors are built once per Gauss--Newton solve and reused by every PCG
    iteration, rather than being rebuilt on each preconditioner application.
    """
    preconditioner_type = normalize_preconditioner_type(preconditioner_type)
    schwarz_preconditioner_mode = normalize_schwarz_preconditioner_mode(
        schwarz_preconditioner_mode
    )

    # Tiled (non-overlapping) Schwarz has its own factor-once stage.
    if preconditioner_type == "block_schwarz":
        factor_batch_size = (
            int(schwarz_batch_size)
            if schwarz_preconditioner_mode == "batched"
            else None
        )

        return make_block_schwarz_solve_stage(
            recipe=recipe,
            n_dom=n_dom,
            tile_shape=block_schwarz_tile_shape,
            cg_tol=cg_tol,
            cg_maxiter=cg_maxiter,
            precond_jitter=precond_jitter,
            relative_jitter=schwarz_relative_jitter,
            factor_dtype=schwarz_factor_dtype,
            factor_batch_size=factor_batch_size,
        )

    bs = int(recipe.block_size)
    m_local = int(recipe.shape[0] // bs)

    diag_pair_idx = jnp.asarray(recipe.diag_pair_idx, dtype=jnp.int32)
    diag_block_ids = jnp.asarray(recipe.diag_block_ids, dtype=jnp.int32)

    # Gramian-vector product from the stored upper block pairs.
    block_matvec = make_block_gramian_matvec(recipe)

    # --- Static patch metadata for the overlapping Schwarz variants ---
    if preconditioner_type in ("cross", "king"):
        schwarz_data = build_additive_schwarz_data(
            n_dom=n_dom,
            recipe=recipe,
            patch_type=preconditioner_type,
            patch_radius=patch_radius,
        )
        schwarz_data = dict(schwarz_data)
        schwarz_data["schwarz_preconditioner_mode"] = schwarz_preconditioner_mode
        schwarz_data["factor_dtype"] = (
            "matrix" if schwarz_factor_dtype is None else str(schwarz_factor_dtype)
        )
        schwarz_data["relative_jitter"] = bool(schwarz_relative_jitter)

        if schwarz_preconditioner_mode == "batched":
            schwarz_data = add_batched_schwarz_arrays(
                schwarz_data,
                batch_size=schwarz_batch_size,
            )
        else:
            n_patches = int(schwarz_data["patch_ids"].shape[0])
            schwarz_data["batch_size"] = None
            schwarz_data["num_batches"] = None
            schwarz_data["num_patches"] = n_patches
            schwarz_data["num_patches_padded"] = n_patches
            schwarz_data["factorization_mode"] = "factor_once_full_batch"
    else:
        schwarz_data = None

    @jax.jit
    def solve_iterative_stage(jt_r, blocks_mu):
        def A(vector):
            return block_matvec(blocks_mu, vector)

        if preconditioner_type == "none":
            preconditioner = None

        elif preconditioner_type == "block_jacobi":
            # One dense n x n Cholesky per subdomain block.
            L_diag = build_block_cholesky_preconditioner_from_indices(
                blocks_mu=blocks_mu,
                diag_pair_idx=diag_pair_idx,
                diag_block_ids=diag_block_ids,
                m=m_local,
                block_size=bs,
                jitter=precond_jitter,
            )

            def preconditioner(vector):
                return apply_block_cholesky_preconditioner(L_diag, vector)

        else:
            # Overlapping additive Schwarz: factor every patch once per solve.
            if schwarz_preconditioner_mode == "full_batch":
                L_schwarz = build_additive_schwarz_cholesky_factors(
                    blocks_mu=blocks_mu,
                    schwarz_data=schwarz_data,
                    m=m_local,
                    block_size=bs,
                    jitter=precond_jitter,
                    relative_jitter=schwarz_relative_jitter,
                    factor_dtype=schwarz_factor_dtype,
                )
            else:
                # Assembly temporaries are batched, but every factor is
                # retained and reused in all PCG iterations.
                L_schwarz = build_schwarz_cholesky_factors_batched_once(
                    blocks_mu=blocks_mu,
                    schwarz_data=schwarz_data,
                    block_size=bs,
                    jitter=precond_jitter,
                    relative_jitter=schwarz_relative_jitter,
                    factor_dtype=schwarz_factor_dtype,
                )

            def preconditioner(vector):
                return apply_additive_schwarz_preconditioner(
                    L=L_schwarz,
                    schwarz_data=schwarz_data,
                    r=vector,
                    m=m_local,
                    block_size=bs,
                )

        return pcg_instrumented(
            A,
            jt_r,
            M=preconditioner,
            tol=cg_tol,
            atol=0.0,
            maxiter=cg_maxiter,
        )

    return solve_iterative_stage, schwarz_data
