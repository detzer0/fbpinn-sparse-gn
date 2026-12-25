"""Preconditioned conjugate gradients with iteration diagnostics.

Single implementation shared by :mod:`fbpinn_sparse_gn.solvers` and
:mod:`fbpinn_sparse_gn.preconditioners`; both previously carried their own
near-identical copy.

The iteration is the standard PCG recurrence on the damped Gauss--Newton system
``G_mu dtheta = J^T r``.  Everything is written with ``lax.while_loop`` so the
whole solve stays inside one XLA executable and no host synchronisation happens
per iteration.  Guard flags keep the loop finite when the operator or the
preconditioner produces a non-finite or non-positive curvature value, in which
case the step is frozen rather than propagating NaNs into the parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["pcg_instrumented"]


def pcg_instrumented(
    A,
    b,
    M=None,
    x0=None,
    tol=1.0e-6,
    atol=0.0,
    maxiter=500,
):
    """Preconditioned CG returning the iterate and convergence diagnostics.

    Inputs
    ------
    A : callable
        Matrix-vector product ``v -> G_mu v``.
    b : array
        Right-hand side, i.e. the gradient ``J^T r``.
    M : callable, optional
        Preconditioner application ``r -> M^{-1} r``.  ``None`` is the identity.
    x0 : array, optional
        Initial guess.  When omitted the initial residual is exactly ``b``, so
        no extra operator application is needed.
    tol : float, optional
        Relative stopping tolerance ``eps_CG``; the iteration stops once
        ``||r_m|| <= max(tol * ||b||, atol)``.
    atol : float, optional
        Absolute stopping tolerance.
    maxiter : int, optional
        Maximum number of iterations ``m_max``.

    Outputs
    -------
    x : array
        Approximate solution.
    iteration : int32
        Number of iterations performed.
    relative_residual : float
        ``||r_m|| / ||b||`` at exit.
    converged : bool
        Whether the residual criterion was met.  The residual criterion is
        authoritative: exact convergence can make ``rz`` vanish and clear the
        internal guard flag in the final update, which does not mean failure.
    """
    if M is None:
        M = lambda r: r

    if not jnp.issubdtype(b.dtype, jnp.floating):
        raise TypeError(f"PCG requires a real floating dtype; got {b.dtype}.")

    real_dtype = b.dtype
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    tol = jnp.asarray(tol, dtype=real_dtype)
    atol = jnp.asarray(atol, dtype=real_dtype)
    maxiter = int(maxiter)

    # --- Initial residual; a zero guess avoids one Gramian matvec ---
    if x0 is None:
        x0 = jnp.zeros_like(b)
        r0 = b
    else:
        r0 = b - A(x0)

    b2 = jnp.real(jnp.vdot(b, b))
    b_norm = jnp.sqrt(jnp.maximum(b2, tiny))

    threshold = jnp.maximum(tol * b_norm, atol)
    threshold2 = threshold * threshold

    z0 = M(r0)
    p0 = z0

    rz0 = jnp.real(jnp.vdot(r0, z0))
    r2_0 = jnp.real(jnp.vdot(r0, r0))

    # State: (iteration, x, r, p, r.z, ||r||^2, converged, valid)
    state0 = (
        jnp.asarray(0, dtype=jnp.int32),
        x0,
        r0,
        p0,
        rz0,
        r2_0,
        r2_0 <= threshold2,
        jnp.isfinite(rz0) & jnp.isfinite(r2_0),
    )

    def cond_fun(state):
        iteration, _, _, _, _, _, converged, valid = state

        return (iteration < maxiter) & (~converged) & valid

    def body_fun(state):
        iteration, x, r, p, rz, _, _, valid = state

        Ap = A(p)
        pAp = jnp.real(jnp.vdot(p, Ap))

        # Freeze the step on non-finite or non-positive curvature.
        safe_alpha = (
            valid & jnp.isfinite(pAp) & jnp.isfinite(rz) & (pAp > tiny)
        )
        alpha = jnp.where(
            safe_alpha,
            rz / pAp,
            jnp.asarray(0.0, dtype=real_dtype),
        )

        x_new = x + alpha * p
        r_new = r - alpha * Ap
        r2_new = jnp.real(jnp.vdot(r_new, r_new))
        converged_new = r2_new <= threshold2

        z_new = M(r_new)
        rz_new = jnp.real(jnp.vdot(r_new, z_new))

        safe_beta = (
            safe_alpha
            & jnp.isfinite(rz_new)
            & jnp.isfinite(r2_new)
            & ((rz_new > tiny) | converged_new)
            & (jnp.abs(rz) > tiny)
        )
        beta = jnp.where(
            safe_beta & (~converged_new),
            rz_new / rz,
            jnp.asarray(0.0, dtype=real_dtype),
        )

        p_new = z_new + beta * p

        return (
            iteration + 1,
            x_new,
            r_new,
            p_new,
            rz_new,
            r2_new,
            converged_new,
            safe_beta | converged_new,
        )

    iteration, x, _, _, _, r2, _, _ = jax.lax.while_loop(
        cond_fun,
        body_fun,
        state0,
    )

    relative_residual = jnp.sqrt(jnp.maximum(r2, 0.0)) / jnp.maximum(
        b_norm, tiny
    )

    # The residual test alone decides convergence (see the docstring).
    converged = jnp.isfinite(relative_residual) & (r2 <= threshold2)

    return x, iteration, relative_residual, converged
