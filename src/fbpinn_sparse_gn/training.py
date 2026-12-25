"""Timing, bookkeeping and the Adam baseline.

The Gauss--Newton loop itself deliberately stays in the notebooks: seeing the
five stages (sparse AD -> ``J^T r`` -> Gramian -> linear solve -> line search)
written out is the point of the examples.  What lives here is everything around
that loop which was copied verbatim between notebooks:

* accurate stage timing on an accelerator (:func:`timed_stage`), which needs an
  explicit ``block_until_ready`` because JAX dispatches asynchronously;
* the per-iteration record / per-run summary bookkeeping that produces the CSV
  tables and the convergence figures;
* the Adam baseline, including the "classical PINN" gradient path.

Timing convention
-----------------
``optimization_wall_time_s`` excludes compilation, warm-up and every test-grid
diagnostic, and iteration 0 is the initialisation.  Only quantities measured
this way are comparable between optimisers.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "as_ablation_tuple",
    "synchronize_tree",
    "timed_stage",
    "copy_tree",
    "RunRecorder",
    "run_summary",
    "make_unravel_keep_dtype",
    "make_adam_chunk",
]


# ======================================================================
# Configuration and device helpers
# ======================================================================


def as_ablation_tuple(value, name):
    """Accept a single value (``2.4``, ``(2.4)``, ``0``) or any sequence.

    Ablation axes in the notebooks may be written either way; this normalises
    both to a tuple so the sweep code has one shape to deal with.
    """
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{name} must be a number or a sequence of numbers, got {value!r}."
        )

    if np.ndim(value) == 0:
        return (value.item() if hasattr(value, "item") else value,)

    return tuple(np.asarray(value).ravel().tolist())


def synchronize_tree(tree):
    """Block until every array in ``tree`` is materialised.

    JAX dispatch is asynchronous, so without this a "stage time" would measure
    queueing rather than computation.
    """
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()

    return tree


def timed_stage(function, *args, **kwargs):
    """Run one stage and return ``(output, elapsed_seconds)``."""
    start = time.perf_counter()
    output = function(*args, **kwargs)
    synchronize_tree(output)

    return output, time.perf_counter() - start


def copy_tree(tree):
    """Deep copy a parameter pytree, so runs cannot alias each other."""
    return jax.tree_util.tree_map(lambda value: jnp.array(value, copy=True), tree)


# ======================================================================
# Per-iteration records and per-run summaries
# ======================================================================


class RunRecorder:
    """Collect per-iteration rows of one optimisation run.

    Separates optimisation time from diagnostic time: the clock passed to
    :meth:`record` is the optimiser's own accumulated time, while the test-grid
    evaluation performed inside :meth:`record` is charged to a separate
    counter and excluded from every reported wall time.

    Inputs
    ------
    metadata : dict
        Constant columns (problem case, overlap ratio, ...) copied into rows.
    optimizer : str
        ``"gauss_newton"`` or ``"adam"``.
    seed : int
        Initialisation seed of this run.
    diagnostics_fn : callable or None
        ``params -> dict`` of diagnostic columns, e.g. relative errors and the
        test loss.  Called only when ``record(..., evaluate=True)``.
    normalize_keys : sequence[str], optional
        Diagnostic columns additionally stored normalised by their value at the
        first evaluation, under ``"normalized_<key>"``.
    """

    def __init__(
        self,
        metadata,
        optimizer,
        seed,
        diagnostics_fn=None,
        normalize_keys=("test_loss",),
    ):
        self.metadata = dict(metadata)
        self.optimizer = str(optimizer)
        self.seed = int(seed)
        self.diagnostics_fn = diagnostics_fn
        self.normalize_keys = tuple(normalize_keys)

        self.records = []
        self.diagnostic_wall_time_s = 0.0
        self._initial = {}

    def record(
        self,
        iteration,
        loss_value,
        params,
        *,
        optimization_wall_time_s,
        evaluate=True,
        extra=None,
    ):
        """Append one row; returns it so the caller can print a live line."""
        row = {
            **self.metadata,
            "optimizer": self.optimizer,
            "seed": self.seed,
            "iteration": int(iteration),
            "loss": float(loss_value),
            "optimization_wall_time_s": float(optimization_wall_time_s),
        }

        diagnostics = {}

        if evaluate and self.diagnostics_fn is not None:
            start = time.perf_counter()
            diagnostics = dict(self.diagnostics_fn(params))
            self.diagnostic_wall_time_s += time.perf_counter() - start

        for key in self.normalize_keys:
            value = diagnostics.get(key, np.nan)

            if key not in self._initial and np.isfinite(value):
                self._initial[key] = value

            reference = self._initial.get(key)
            diagnostics[f"normalized_{key}"] = (
                value / reference
                if reference and np.isfinite(value)
                else np.nan
            )

        row.update(diagnostics)

        if extra:
            row.update(extra)

        self.records.append(row)

        return row

    def last_finite(self, key):
        """Most recent finite value of ``key`` across the recorded rows."""
        return next(
            (
                row[key]
                for row in reversed(self.records)
                if np.isfinite(row.get(key, np.nan))
            ),
            np.nan,
        )

    def mean_of(self, key):
        """Mean of ``key`` over all rows except the initialisation."""
        values = [row.get(key, np.nan) for row in self.records[1:]]

        return float(np.nanmean(values)) if values else np.nan


def run_summary(
    recorder,
    *,
    optimization_time_s,
    elapsed_s,
    extra=None,
):
    """Collapse one run's records into a single summary row.

    Inputs
    ------
    recorder : RunRecorder
        The recorder of the finished run.
    optimization_time_s : float
        Accumulated optimiser wall time, diagnostics excluded.
    elapsed_s : float
        Total measured wall time of the run.
    extra : dict, optional
        Additional columns, e.g. mean per-stage times.

    Outputs
    -------
    dict
        One summary row.
    """
    records = recorder.records

    summary = {
        **recorder.metadata,
        "optimizer": recorder.optimizer,
        "seed": recorder.seed,
        "completed_iterations": int(records[-1]["iteration"]),
        "optimization_wall_time_s": optimization_time_s,
        "diagnostic_wall_time_s": recorder.diagnostic_wall_time_s,
        "measured_run_elapsed_s": elapsed_s,
        "initial_loss": records[0]["loss"],
        "final_loss": records[-1]["loss"],
        "status": "completed",
    }

    # Carry the last finite value of every diagnostic column.
    diagnostic_keys = [
        key
        for key in records[-1]
        if key
        not in summary
        and key
        not in ("iteration", "loss", "optimization_wall_time_s")
        and isinstance(records[-1][key], (int, float, np.floating))
    ]

    for key in diagnostic_keys:
        summary[f"final_{key}"] = recorder.last_finite(key)

    if extra:
        summary.update(extra)

    return summary


# ======================================================================
# Adam baseline
# ======================================================================


def make_unravel_keep_dtype(template, n_blocks):
    """Subdomain-major unravel that preserves the dtype of ``theta``.

    :func:`~fbpinn_sparse_gn.gn_utils.pack_params_by_subdomain` casts back to
    the dtype of the template, which would silently promote a float32 Adam run
    to float64.  This variant keeps whatever dtype ``theta`` has, with the same
    ordering.

    Inputs
    ------
    template : pytree
        Parameter pytree giving the structure and leaf shapes.
    n_blocks : int
        Number of subdomains ``K``.

    Outputs
    -------
    callable
        ``theta -> params`` preserving ``theta.dtype``.
    """
    leaves, treedef = jax.tree_util.tree_flatten(template)

    tails = [tuple(int(v) for v in leaf.shape[1:]) for leaf in leaves]
    sizes = [int(np.prod(tail)) if tail else 1 for tail in tails]
    offsets = np.cumsum(sizes)[:-1].tolist()
    block = int(sum(sizes))

    def unravel(theta):
        blocks = theta.reshape((n_blocks, block))
        pieces = jnp.split(blocks, offsets, axis=1) if offsets else [blocks]

        return jax.tree_util.tree_unflatten(
            treedef,
            [
                piece.reshape((n_blocks,) + tail)
                for piece, tail in zip(pieces, tails)
            ],
        )

    return unravel


def make_adam_chunk(
    value_and_grad_fn,
    num_steps,
    dtype,
    *,
    learning_rate=1.0e-2,
    lr_transition_steps=2000,
    lr_decay_rate=0.9,
    lr_staircase=False,
    beta1=0.9,
    beta2=0.999,
    eps=1.0e-8,
):
    """Compile ``num_steps`` Adam steps into one ``lax.scan``.

    Uses the optax conventions, with bias correction
    ``m_hat = m / (1 - beta1^k)``, ``v_hat = v / (1 - beta2^k)`` and the
    exponential-decay schedule ``alpha_k = alpha_0 * gamma^(k / T)``
    (floored when ``lr_staircase``).

    Running Adam in compiled chunks rather than step by step is what makes the
    comparison fair: the per-step host overhead would otherwise dominate the
    measured Adam wall time.

    Inputs
    ------
    value_and_grad_fn : callable
        ``(theta, data) -> (loss, gradient)``.
    num_steps : int
        Steps per compiled chunk.
    dtype : numpy dtype
        Working dtype.
    learning_rate, lr_transition_steps, lr_decay_rate, lr_staircase : optional
        Schedule parameters.
    beta1, beta2, eps : optional
        Adam moment and stabilisation parameters.

    Outputs
    -------
    callable
        JIT-compiled ``(theta, m1, m2, count, data) ->
        (theta, m1, m2, count)``.
    """
    lr0 = jnp.asarray(learning_rate, dtype=dtype)
    decay = jnp.asarray(lr_decay_rate, dtype=dtype)
    transition = jnp.asarray(lr_transition_steps, dtype=dtype)
    b1 = jnp.asarray(beta1, dtype=dtype)
    b2 = jnp.asarray(beta2, dtype=dtype)
    eps = jnp.asarray(eps, dtype=dtype)

    def chunk(theta, m1, m2, count, data):
        def body(carry, _):
            theta, m1, m2, count = carry

            loss, grad = value_and_grad_fn(theta, data)

            # Exponential decay of the learning rate.
            exponent = count.astype(dtype) / transition

            if lr_staircase:
                exponent = jnp.floor(exponent)

            learning_rate_k = lr0 * decay**exponent

            # First and second moment estimates.
            m1 = b1 * m1 + (1.0 - b1) * grad
            m2 = b2 * m2 + (1.0 - b2) * grad * grad

            # Bias correction and update.
            count_next = count + 1
            k = count_next.astype(dtype)
            m1_hat = m1 / (1.0 - b1**k)
            m2_hat = m2 / (1.0 - b2**k)

            theta = theta - learning_rate_k * m1_hat / (jnp.sqrt(m2_hat) + eps)

            return (theta, m1, m2, count_next), loss

        (theta, m1, m2, count), _ = jax.lax.scan(
            body,
            (theta, m1, m2, count),
            xs=None,
            length=int(num_steps),
        )

        return theta, m1, m2, count

    return jax.jit(chunk)
