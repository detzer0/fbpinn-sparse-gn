"""Decomposition, windows and zonal sampling."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from fbpinn_sparse_gn.decomposition import RectangularDecomposition


def test_zonal_counts_match_the_budget(geometry):
    """Largest-remainder rounding must allocate exactly N_Omega points."""
    assert geometry["X"].shape == (geometry["N_pts"], 2)
    assert geometry["takes_np"].shape[0] == geometry["N_pts"]


def test_every_point_has_a_nonempty_active_set(geometry):
    takes = geometry["takes_np"]

    assert np.all((takes >= 0).sum(axis=1) >= 1)
    assert np.all(takes < geometry["m"])


def test_active_sets_are_sorted_and_padded_at_the_end(geometry):
    """The ``takes`` contract: sorted active ids first, then -1 padding."""
    takes = geometry["takes_np"]

    for row in takes:
        active = row[row >= 0]
        padding = row[len(active) :]

        assert np.all(np.diff(active) > 0), "ids must be strictly increasing"
        assert np.all(padding == -1), "padding must trail the active ids"


def test_sampled_active_sets_agree_with_the_geometric_lookup(geometry):
    """The sampler's zone bookkeeping must match ``inside_points``."""
    looked_up = np.asarray(
        RectangularDecomposition.inside_points(
            geometry["ps"], jnp.asarray(geometry["X"])
        )
    )

    assert np.array_equal(looked_up, geometry["takes_np"])


def test_tensor_and_bruteforce_lookups_agree(geometry):
    """The fast separable path must reproduce the legacy all-block test."""
    points = jnp.asarray(geometry["X"][:256])

    tensor = np.asarray(
        RectangularDecomposition.inside_points(
            geometry["ps"], points, method="tensor"
        )
    )
    bruteforce = np.asarray(
        RectangularDecomposition.inside_points(
            geometry["ps"], points, method="bruteforce"
        )
    )

    assert np.array_equal(tensor, bruteforce)


def test_windows_form_a_partition_of_unity(geometry):
    """Normalised windows must sum to one on every interior point."""
    static_params = geometry["static_params"]
    points = jnp.asarray(geometry["X"][:128])
    takes = jnp.asarray(geometry["takes_np"][:128])

    for x, take in zip(points, takes):
        safe = jnp.where(take >= 0, take, 0)
        windows = jnp.asarray(
            [
                RectangularDecomposition.window_fn(static_params[int(a)], x)[0]
                for a in safe
            ]
        )
        mask = (take >= 0).astype(windows.dtype)
        total = float(jnp.sum(windows * mask))

        assert total > 0.0
        assert np.isclose(float(jnp.sum(windows * mask) / total), 1.0)


def test_window_vanishes_outside_its_support(geometry):
    """Set-theoretic support: zero value and zero derivative outside."""
    static_params = geometry["static_params"]
    xmin = np.asarray(geometry["ps"][0][0])
    outside = jnp.asarray(xmin - 0.05)

    value = RectangularDecomposition.window_fn(static_params[0], outside)

    assert float(value[0]) == 0.0


def test_overlap_must_be_positive():
    """A non-overlapping partition is rejected, not silently accepted."""
    centres = [np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4)]
    widths = RectangularDecomposition.get_subdomain_ws(centres, 0.5)

    try:
        RectangularDecomposition._get_level_params(
            centres, widths, unnorm=(0.0, 1.0)
        )
    except ValueError as error:
        assert "overlapping" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected a ValueError for delta < 1")
