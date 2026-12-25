"""Overlapping rectangular domain decomposition and zonal collocation sampling.

This module implements the geometry layer of the method:

* the tensor-product family of overlapping subdomains
  :math:`\\Omega_\\alpha` and their squared-cosine partition-of-unity windows
  :math:`w_\\alpha`;
* **zonal sampling** -- the collocation cloud is drawn zone by zone, where a
  *zone* is a cell on which the active subdomain set is constant.  Volume
  proportional counts (largest-remainder rounding) make the cloud independent of
  the overlap ratio :math:`\\delta`, so different overlaps see the same point
  density;
* the **active sets** :math:`T_q = \\{\\alpha : x_q \\in \\Omega_\\alpha\\}`,
  returned as the padded integer array ``takes``.  ``takes`` is the single
  object from which every sparsity structure in this package is derived: the
  structural Jacobian pattern, both colourings, and the Gramian block pattern.

The implementation is dimension independent for 1D, 2D and 3D tensor-product
domains; the plotting helper supports 2D and 3D.

Notation (paper -> code)
------------------------
``K``/``m``            number of subdomains, ``prod(n_dom)``
``delta``              overlap ratio ``overlap_ratio``
``N_Omega``/``N_pts``  number of collocation points
``T_q``                row ``q`` of ``takes``, padded with ``-1``
"""

from __future__ import annotations

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap

__all__ = [
    "Cycle",
    "RectangularDecomposition",
    "build_decomposition",
    "subdomain_half_width",
]


class Cycle:
    """Cyclic list, used to recycle a finite colour palette when plotting."""

    def __init__(self, l):
        self.l = l
        self.n = len(l)

    def __getitem__(self, i):
        return self.l[i % self.n]


def subdomain_half_width(overlap, n_subdomains):
    """Half-width ``sigma`` of one subdomain window on a unit interval.

    Matches the centres/widths produced by :func:`build_decomposition`, so it can
    be used to report the number of window half-widths per PDE length scale
    before anything is built.

    Inputs
    ------
    overlap : float
        Overlap ratio ``delta``.
    n_subdomains : int
        Number of subdomains along the axis.

    Outputs
    -------
    float
        Half-width of a single window.
    """
    overlap, n_subdomains = float(overlap), int(n_subdomains)

    a1 = overlap / 2.0 / (overlap - 1.0 + n_subdomains) - 0.001
    b1 = 1.0 - a1 + 0.001

    return overlap * (b1 - a1) / (n_subdomains - 1) / 2.0


class RectangularDecomposition:
    """Hyperrectangular subdomains on a regular tensor-product grid.

    Subdomains are stored as arrays of centres and widths per coordinate
    direction.  The flattened subdomain ordering is the C-order tensor-product
    ordering of ``np.meshgrid(..., indexing="ij")``, which is also the block
    ordering assumed by the colourings and by the Gramian recipes.
    """

    # ------------------------------------------------------------------
    # Subdomain extents
    # ------------------------------------------------------------------

    @staticmethod
    def _get_level_params(subdomain_xs, subdomain_ws, unnorm):
        """Build the static per-subdomain support metadata.

        Inputs
        ------
        subdomain_xs : sequence[array_like]
            Subdomain centres per coordinate direction.
        subdomain_ws : sequence[array_like]
            Subdomain widths per coordinate direction.
        unnorm : tuple
            Retained for compatibility with the earlier implementation; unused.

        Outputs
        -------
        [xmins, xmaxs, wmins, wmaxs] : list[ndarray]
            Each of shape ``(m, xd)``: support bounds and the overlap widths on
            the lower/upper side of every subdomain in every direction.
        """
        xd = len(subdomain_xs)

        # Subdomain extents on the tensor-product grid.
        xs = np.stack(np.meshgrid(*subdomain_xs, indexing="ij"), 0)  # (xd, nm)
        ws = np.stack(np.meshgrid(*subdomain_ws, indexing="ij"), 0)  # (xd, nm)

        if xs.shape != ws.shape:
            raise ValueError("shape of subdomain_ws not same as subdomain_xs")

        xmins, xmaxs = xs - (ws / 2), xs + (ws / 2)

        # Overlap widths; the single-subdomain value is the default.
        wmins = 0.5 * (xmaxs - xmins)
        wmaxs = 0.5 * (xmaxs - xmins)

        for i in range(xd):
            # Interior slices: the overlap with the neighbour along axis i.
            sl0, sl1 = [slice(None)] * xd, [slice(None)] * xd
            sl0[i] = slice(None, -1)
            sl1[i] = slice(1, None)
            sl0, sl1 = (i,) + tuple(sl0), (i,) + tuple(sl1)
            wmaxs[sl0] = wmins[sl1] = xmaxs[sl0] - xmins[sl1]

            # Edge slices: outer sides have no neighbour, mirror the inner one.
            sl0, sl1 = [slice(None)] * xd, [slice(None)] * xd
            sl0[i] = 0
            sl1[i] = -1
            sl0, sl1 = (i,) + tuple(sl0), (i,) + tuple(sl1)
            wmins[sl0] = wmaxs[sl0]
            wmaxs[sl1] = wmins[sl1]

        if (wmins <= 0).any() or (wmaxs <= 0).any():
            raise ValueError("some subdomains are not overlapping!")

        # Flatten to subdomain-major (m, xd) layout.
        flatten = lambda x: (x.reshape(xd, -1)).T
        xmins, xmaxs = flatten(xmins), flatten(xmaxs)  # (m, xd)
        wmins, wmaxs = flatten(wmins), flatten(wmaxs)  # (m, xd)

        # Retained for compatibility with the earlier implementation.
        _ = unnorm * np.ones((xmins.shape[0], 1, 1))

        return [xmins, xmaxs, wmins, wmaxs]

    @staticmethod
    def get_subdomain_ws(subdomain_xs, width):
        """Uniform subdomain widths from centres and an overlap ratio.

        Inputs
        ------
        subdomain_xs : sequence[array_like]
            Subdomain centres per coordinate direction (>= 2 per direction).
        width : float
            Overlap ratio ``delta``; the width is ``delta`` times the smallest
            centre spacing, so ``delta > 1`` guarantees overlap.

        Outputs
        -------
        list[ndarray]
            Width array per coordinate direction.
        """
        widths = []

        for axis in subdomain_xs:
            axis = np.asarray(axis)

            if axis.size < 2:
                raise ValueError(
                    "Each coordinate direction needs at least two centres"
                )

            widths.append(width * np.min(np.diff(axis)) * np.ones_like(axis))

        return widths

    # ------------------------------------------------------------------
    # Zone geometry: cells on which the active subdomain set is constant
    # ------------------------------------------------------------------

    @staticmethod
    def _axis_strips(idx, centers, hs, n):
        """Strips inside one subdomain along one axis with a constant active set.

        Unlike the original two-dimensional helper, all potentially overlapping
        intervals are checked, so the result stays valid when the overlap reaches
        beyond immediate neighbours (``delta > 2``).

        Outputs
        -------
        list[tuple]
            ``(lo, hi, multiplicity, active_indices)`` per strip.
        """
        centers = np.asarray(centers, dtype=np.float64).reshape(-1)
        hs = np.asarray(hs, dtype=np.float64)

        if hs.ndim == 0:
            hs = np.full_like(centers, float(hs))
        else:
            hs = hs.reshape(-1)

        if len(centers) != int(n) or len(hs) != int(n):
            raise ValueError("centers, hs and n must describe the same axis")

        left = centers - hs
        right = centers + hs

        lo = max(0.0, float(left[idx]))
        hi = min(1.0, float(right[idx]))

        # Candidate breakpoints: every support endpoint clipped into [lo, hi].
        candidate_bounds = [lo, hi]
        candidate_bounds.extend(np.clip(left, lo, hi).tolist())
        candidate_bounds.extend(np.clip(right, lo, hi).tolist())
        bounds = np.unique(np.round(candidate_bounds, 14))
        bounds = bounds[(bounds >= lo) & (bounds <= hi)]

        strips = []

        for s_lo, s_hi in zip(bounds[:-1], bounds[1:]):
            if s_hi - s_lo < 1.0e-14:
                continue

            # The active set is constant on the strip, so test its midpoint.
            midpoint = 0.5 * (s_lo + s_hi)
            active = np.flatnonzero(
                (midpoint > left + 1.0e-14) & (midpoint < right - 1.0e-14)
            )

            if active.size == 0:
                continue

            strips.append(
                (
                    float(s_lo),
                    float(s_hi),
                    int(active.size),
                    active.astype(int).tolist(),
                )
            )

        return strips

    @staticmethod
    def compute_zones_with_neighbors_nd(
        multi_index,
        subdomain_xs,
        subdomain_ws,
    ):
        """Zones inside one tensor-product subdomain, in any dimension.

        Inputs
        ------
        multi_index : sequence[int]
            Grid index ``a_alpha`` of the subdomain.
        subdomain_xs, subdomain_ws : sequence[array_like]
            Centres and widths per coordinate direction.

        Outputs
        -------
        list[tuple]
            ``(lows, highs, multiplicity, neighbours)`` per zone, where ``lows``
            and ``highs`` are length-``d`` arrays and ``neighbours`` holds the
            flat ids of the subdomains active on that zone.
        """
        multi_index = tuple(int(i) for i in multi_index)
        dim = len(subdomain_xs)
        n_dom = tuple(len(axis) for axis in subdomain_xs)

        if len(multi_index) != dim or len(subdomain_ws) != dim:
            raise ValueError(
                "multi_index, subdomain_xs and subdomain_ws disagree"
            )

        # A zone is a tensor product of per-axis strips.
        axis_strips = []

        for axis in range(dim):
            half_widths = np.asarray(subdomain_ws[axis], dtype=np.float64) / 2
            axis_strips.append(
                RectangularDecomposition._axis_strips(
                    multi_index[axis],
                    subdomain_xs[axis],
                    half_widths,
                    n_dom[axis],
                )
            )

        zones = []

        for strips in product(*axis_strips):
            lows = np.asarray([strip[0] for strip in strips], dtype=np.float64)
            highs = np.asarray([strip[1] for strip in strips], dtype=np.float64)
            active_axes = [strip[3] for strip in strips]

            # Active subdomains of the zone = product of the per-axis actives.
            neighbours = sorted(
                int(np.ravel_multi_index(index, n_dom, order="C"))
                for index in product(*active_axes)
            )

            zones.append((lows, highs, len(neighbours), neighbours))

        return zones

    @staticmethod
    def compute_zones_with_neighbors(i, j, centers_x, centers_y, h_x, h_y):
        """Two-dimensional compatibility wrapper for the earlier API."""
        zones_nd = RectangularDecomposition.compute_zones_with_neighbors_nd(
            (i, j),
            [centers_x, centers_y],
            [2 * np.asarray(h_x), 2 * np.asarray(h_y)],
        )

        return [
            (
                lows[0],
                highs[0],
                lows[1],
                highs[1],
                multiplicity,
                neighbours,
            )
            for lows, highs, multiplicity, neighbours in zones_nd
        ]

    @staticmethod
    def _axis_cells(centers, widths):
        """Partition one coordinate axis into constant-active-set cells."""
        centers = np.asarray(centers, dtype=np.float64).reshape(-1)
        widths = np.asarray(widths, dtype=np.float64).reshape(-1)

        if centers.shape != widths.shape:
            raise ValueError("centers and widths must have the same shape")

        left = centers - widths / 2
        right = centers + widths / 2

        # Breakpoints of the active set: all support endpoints inside [0, 1].
        boundaries = [0.0, 1.0]
        boundaries.extend(np.clip(left, 0.0, 1.0).tolist())
        boundaries.extend(np.clip(right, 0.0, 1.0).tolist())
        boundaries = np.unique(np.round(boundaries, 14))

        cells = []

        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            if hi - lo < 1.0e-14:
                continue

            midpoint = 0.5 * (lo + hi)
            active = np.flatnonzero(
                (midpoint > left + 1.0e-14) & (midpoint < right - 1.0e-14)
            )

            if active.size == 0:
                raise RuntimeError(
                    f"The decomposition does not cover axis interval ({lo}, {hi})."
                )

            cells.append((float(lo), float(hi), active.astype(np.int32)))

        return cells

    # ------------------------------------------------------------------
    # Zonal collocation sampling
    # ------------------------------------------------------------------

    @staticmethod
    def sample_global_points_by_zone_type(
        n_dom,
        subdomain_xs,
        subdomain_ws,
        N_pts,
        seed=0,
        ensure_one_per_zone=False,
        return_metadata=False,
    ):
        """Sample one global collocation cloud using the ND zone decomposition.

        A zone is a tensor-product cell on which the active subdomain set is
        constant.  Counts are assigned proportionally to zone volume using the
        largest-remainder method.  If ``ensure_one_per_zone`` is true, one point
        is allocated to each zone before distributing the remaining points.

        Inputs
        ------
        n_dom : sequence[int]
            Number of subdomains in every coordinate direction.
        subdomain_xs, subdomain_ws : sequence[array_like]
            One-dimensional centre and width arrays for every coordinate.
        N_pts : int
            Total number of global collocation points ``N_Omega``.
        seed : int, optional
            NumPy random seed.
        ensure_one_per_zone : bool, optional
            Guarantee at least one point in every nonempty zone.
        return_metadata : bool, optional
            If true, also return the list of zones and their integer counts.

        Outputs
        -------
        X_train : (N_pts, d) ndarray
            Global collocation points.
        takes : (N_pts, kmax) int ndarray
            Active subdomain ids per point, padded with ``-1``.
        zone_mult : (N_pts,) int ndarray
            Active-set multiplicity ``|T_q|`` of every point.
        zones, counts : optional
            Zone dictionaries and the corresponding integer point counts.
        """
        n_dom = tuple(int(v) for v in n_dom)
        dim = len(n_dom)
        N_pts = int(N_pts)

        if dim == 0 or any(v <= 0 for v in n_dom):
            raise ValueError("n_dom must contain positive integers")
        if len(subdomain_xs) != dim or len(subdomain_ws) != dim:
            raise ValueError("n_dom, subdomain_xs and subdomain_ws disagree")
        if tuple(len(axis) for axis in subdomain_xs) != n_dom:
            raise ValueError("n_dom does not match the subdomain centre arrays")
        if N_pts < 0:
            raise ValueError("N_pts must be nonnegative")

        # --- Build the zones as products of per-axis constant-active cells ---
        axis_cells = [
            RectangularDecomposition._axis_cells(
                subdomain_xs[axis],
                subdomain_ws[axis],
            )
            for axis in range(dim)
        ]

        zones = []

        for cells in product(*axis_cells):
            lows = np.asarray([cell[0] for cell in cells], dtype=np.float64)
            highs = np.asarray([cell[1] for cell in cells], dtype=np.float64)
            active_axes = [cell[2] for cell in cells]

            neighbours = np.asarray(
                sorted(
                    int(np.ravel_multi_index(index, n_dom, order="C"))
                    for index in product(*active_axes)
                ),
                dtype=np.int32,
            )

            zones.append(
                {
                    "lows": lows,
                    "highs": highs,
                    "multiplicity": int(neighbours.size),
                    "neighbors": neighbours,
                    "volume": float(np.prod(highs - lows)),
                }
            )

        if ensure_one_per_zone and N_pts < len(zones):
            raise ValueError(
                f"N_pts={N_pts} is smaller than the number of zones={len(zones)}"
            )

        # --- Volume-proportional allocation with largest-remainder rounding ---
        volumes = np.asarray([zone["volume"] for zone in zones])

        if not np.isfinite(volumes).all() or volumes.sum() <= 0:
            raise RuntimeError("The zone volumes are invalid")

        weights = volumes / volumes.sum()

        if ensure_one_per_zone:
            counts = np.ones(len(zones), dtype=np.int64)
            remaining = N_pts - len(zones)
        else:
            counts = np.zeros(len(zones), dtype=np.int64)
            remaining = N_pts

        fractional = remaining * weights
        additions = np.floor(fractional).astype(np.int64)
        counts += additions

        # Largest remainders receive the leftover points, so sum(counts)=N_pts.
        deficit = N_pts - int(counts.sum())

        if deficit > 0:
            remainders = fractional - additions
            order = np.argsort(-remainders, kind="stable")
            counts[order[:deficit]] += 1

        # --- Draw the points zone by zone and record the active sets ---
        kmax = max(zone["multiplicity"] for zone in zones)
        rng = np.random.default_rng(seed)

        points_all = []
        takes_all = []
        multiplicities_all = []

        for zone, count in zip(zones, counts):
            count = int(count)

            if count == 0:
                continue

            # Sample from the open cell to avoid support-boundary ambiguity.
            lows_open = np.nextafter(zone["lows"], zone["highs"])
            highs_open = np.nextafter(zone["highs"], zone["lows"])
            points = rng.uniform(lows_open, highs_open, size=(count, dim))

            takes = np.full((count, kmax), -1, dtype=np.int32)
            takes[:, : zone["multiplicity"]] = zone["neighbors"]

            points_all.append(points)
            takes_all.append(takes)
            multiplicities_all.append(
                np.full(count, zone["multiplicity"], dtype=np.int32)
            )

        if N_pts == 0:
            X_train = np.empty((0, dim), dtype=np.float64)
            takes = np.empty((0, kmax), dtype=np.int32)
            zone_mult = np.empty((0,), dtype=np.int32)
        else:
            X_train = np.concatenate(points_all, axis=0)
            takes = np.concatenate(takes_all, axis=0)
            zone_mult = np.concatenate(multiplicities_all, axis=0)

        if return_metadata:
            return X_train, takes, zone_mult, zones, counts

        return X_train, takes, zone_mult

    # ------------------------------------------------------------------
    # Normalisation and partition-of-unity windows
    # ------------------------------------------------------------------

    @staticmethod
    def _split_bounds(params):
        """Split concatenated ``[xmin, xmax]`` static data in any dimension."""
        if params.shape[-1] % 2 != 0:
            raise ValueError(
                "Expected concatenated [xmin, xmax] data with 2*d entries; "
                f"got shape {params.shape}."
            )

        return jnp.split(params, 2, axis=-1)

    @staticmethod
    def norm_fn(params, x):
        """Affine map of a subdomain onto the reference cube ``[-1, 1]^d``."""
        xmin, xmax = RectangularDecomposition._split_bounds(params)

        mu, sd = (xmax + xmin) / 2, (xmax - xmin) / 2

        return (x - mu) / sd

    @staticmethod
    def unnorm_fn(params, u):
        """Output unnormalisation; currently the identity."""
        return u

    @staticmethod
    def window_fn(params, x):
        """Squared-cosine window of one subdomain at one point.

        The window is the tensor product of
        :math:`((1 + \\cos(\\pi \\hat x_\\ell))/2)^2` over the coordinate
        directions, normalised later by the sum over active subdomains to give
        the partition of unity.
        """
        xmin, xmax = RectangularDecomposition._split_bounds(params)

        mu, sd = (xmin + xmax) / 2, (xmax - xmin) / 2
        x_local = (x - mu) / sd
        ws = ((1 + jnp.cos(jnp.pi * x_local)) / 2) ** 2

        # Set-theoretic support: endpoints where the window vanishes are not
        # active.  jnp.where also gives zero derivatives on the inactive side.
        inside = (x > xmin) & (x < xmax)
        ws = jnp.where(inside, ws, 0.0)

        return jnp.prod(ws, axis=-1, keepdims=True)

    # ------------------------------------------------------------------
    # Active-set lookup: points -> subdomains
    # ------------------------------------------------------------------

    @staticmethod
    def _inside_rectangleND(ps, x_batch, ims):
        """Whether one point lies in each selected ND active support."""
        xmins = ps[0][ims]
        xmaxs = ps[1][ims]

        inside = (x_batch > xmins) & (x_batch < xmaxs)

        return jnp.all(inside, axis=-1)

    @staticmethod
    def _inside_take_batch(all_params, x_batch, ims, max_m, inside_fn):
        """Active subdomain ids for one point, packed first with -1 padding."""
        ii = jnp.arange(ims.shape[0]) + 1
        inside_ = inside_fn(all_params, x_batch, ims)

        # Compact the hits to the front via a running count of actives.
        itake = jnp.cumsum(inside_) - 1
        ii_ = ii * inside_

        take = jnp.zeros(max_m, dtype=int) - 1
        take = take.at[itake].add(ii_)

        return take

    @staticmethod
    def _inside_points_bruteforce(static_params, x_batch):
        """Legacy ``O(num_points * num_subdomains)`` active-set lookup."""
        m = int(static_params[0].shape[0])
        ims = jnp.arange(m)
        dd_params = static_params

        xmins_np = np.asarray(jax.device_get(dd_params[0]))
        xmaxs_np = np.asarray(jax.device_get(dd_params[1]))
        wmins_np = np.asarray(jax.device_get(dd_params[2]))

        # Upper bound on the active-set width from the overlap geometry.
        dom_w = xmaxs_np - xmins_np
        default_w = dom_w - wmins_np
        ratios = dom_w / default_w
        overlap_counts = np.ceil(np.max(ratios, axis=0) - 1.0e-12).astype(int)
        max_m = min(int(np.prod(overlap_counts)), m)

        return vmap(
            RectangularDecomposition._inside_take_batch,
            in_axes=(None, 0, None, None, None),
        )(
            dd_params,
            x_batch,
            ims,
            max_m,
            RectangularDecomposition._inside_rectangleND,
        )

    @staticmethod
    def _infer_tensor_product_supports(static_params):
        """Infer the 1D supports per axis from regular ND static metadata.

        Raises ``ValueError`` when the metadata is not a complete, consistently
        ordered C-order tensor grid, which is how :func:`inside_points` decides
        to fall back to the brute-force path.
        """
        xmins = np.asarray(jax.device_get(static_params[0]), dtype=np.float64)
        xmaxs = np.asarray(jax.device_get(static_params[1]), dtype=np.float64)

        if xmins.ndim != 2 or xmaxs.shape != xmins.shape or xmins.shape[0] == 0:
            raise ValueError(
                "Static support bounds must have matching shape (m, dim)."
            )

        m, dim = xmins.shape
        centers = 0.5 * (xmins + xmaxs)

        center_axes = []
        left_axes = []
        right_axes = []

        for axis in range(dim):
            centers_axis, first_indices = np.unique(
                centers[:, axis],
                return_index=True,
            )

            order = np.argsort(centers_axis)
            centers_axis = centers_axis[order]
            first_indices = first_indices[order]

            left_axis = xmins[first_indices, axis]
            right_axis = xmaxs[first_indices, axis]

            if (
                np.any(np.diff(centers_axis) <= 0)
                or np.any(np.diff(left_axis) < 0)
                or np.any(np.diff(right_axis) < 0)
                or np.any(right_axis <= left_axis)
            ):
                raise ValueError(
                    "Support intervals are not monotonically ordered."
                )

            lookup = np.searchsorted(centers_axis, centers[:, axis])

            # Every subdomain must reuse one of the inferred 1D supports.
            if (
                np.any(lookup >= centers_axis.size)
                or not np.allclose(
                    centers_axis[lookup],
                    centers[:, axis],
                    rtol=0.0,
                    atol=1.0e-12,
                )
                or not np.allclose(
                    left_axis[lookup],
                    xmins[:, axis],
                    rtol=0.0,
                    atol=1.0e-12,
                )
                or not np.allclose(
                    right_axis[lookup],
                    xmaxs[:, axis],
                    rtol=0.0,
                    atol=1.0e-12,
                )
            ):
                raise ValueError(
                    "Support bounds vary across tensor-product repetitions."
                )

            center_axes.append(centers_axis)
            left_axes.append(left_axis)
            right_axes.append(right_axis)

        n_dom = tuple(int(axis.size) for axis in center_axes)

        if int(np.prod(n_dom)) != int(m):
            raise ValueError(
                "The supports do not form a complete tensor-product grid."
            )

        expected_centers = np.stack(
            np.meshgrid(*center_axes, indexing="ij"),
            axis=-1,
        ).reshape((-1, dim), order="C")

        if not np.allclose(expected_centers, centers, rtol=0.0, atol=1.0e-12):
            raise ValueError(
                "Subdomain ordering is not the expected C-order tensor grid."
            )

        return tuple(left_axes), tuple(right_axes), n_dom

    @staticmethod
    def _axis_max_overlap(left, right):
        """Maximum number of open support intervals active on one axis."""
        boundaries = np.unique(
            np.concatenate(
                [
                    np.asarray(left, dtype=np.float64),
                    np.asarray(right, dtype=np.float64),
                ]
            )
        )

        if boundaries.size < 2:
            return max(1, int(len(left)))

        midpoints = 0.5 * (boundaries[:-1] + boundaries[1:])

        counts = np.sum(
            (midpoints[:, None] > left[None, :])
            & (midpoints[:, None] < right[None, :]),
            axis=1,
        )

        return max(1, int(np.max(counts, initial=0)))

    @staticmethod
    def _inside_points_tensor_grid(
        static_params,
        x_batch,
        *,
        point_batch_size=131_072,
    ):
        """``O(num_points * p_delta**dim)`` lookup on a regular tensor grid.

        Exploits separability: the active indices along each axis form a
        contiguous run found by two binary searches, so the ND active set is the
        product of ``dim`` short runs instead of a scan over all ``K`` blocks.
        """
        (
            left_axes,
            right_axes,
            n_dom,
        ) = RectangularDecomposition._infer_tensor_product_supports(static_params)

        x_np = np.asarray(jax.device_get(jnp.asarray(x_batch)))

        # Match JAX comparison semantics exactly.  In a float32 runtime, NumPy
        # float64 support bounds are converted to float32 before the original
        # brute-force comparison.
        left_axes = tuple(np.asarray(left, dtype=x_np.dtype) for left in left_axes)
        right_axes = tuple(
            np.asarray(right, dtype=x_np.dtype) for right in right_axes
        )

        if x_np.ndim == 1:
            x_np = x_np[None, :]

        dim = len(n_dom)

        if x_np.ndim != 2 or x_np.shape[1] != dim:
            raise ValueError(
                f"x_batch must have shape (N, {dim}); got {x_np.shape}."
            )

        max_counts = tuple(
            RectangularDecomposition._axis_max_overlap(left, right)
            for left, right in zip(left_axes, right_axes)
        )
        max_m = int(np.prod(max_counts))

        offsets = np.indices(max_counts, dtype=np.int32).reshape((dim, max_m)).T

        strides = np.asarray(
            [int(np.prod(n_dom[axis + 1 :])) for axis in range(dim)],
            dtype=np.int64,
        )

        output = np.full((x_np.shape[0], max_m), -1, dtype=np.int32)

        point_batch_size = int(point_batch_size)

        if point_batch_size <= 0:
            raise ValueError("point_batch_size must be positive.")

        for start in range(0, x_np.shape[0], point_batch_size):
            stop = min(start + point_batch_size, x_np.shape[0])
            points = x_np[start:stop]
            batch_size = stop - start

            starts = np.empty((batch_size, dim), dtype=np.int32)
            counts = np.empty((batch_size, dim), dtype=np.int32)

            # Per axis: the contiguous run of supports containing the point.
            for axis, (left, right) in enumerate(zip(left_axes, right_axes)):
                first_active = np.searchsorted(
                    right,
                    points[:, axis],
                    side="right",
                )
                active_stop = np.searchsorted(
                    left,
                    points[:, axis],
                    side="left",
                )

                starts[:, axis] = first_active
                counts[:, axis] = np.maximum(active_stop - first_active, 0)

            valid = np.ones((batch_size, max_m), dtype=bool)
            flat_ids = np.zeros((batch_size, max_m), dtype=np.int64)

            # Tensor product of the per-axis runs -> flat C-order block ids.
            for axis in range(dim):
                axis_offsets = offsets[:, axis]
                axis_indices = starts[:, axis, None] + axis_offsets[None, :]

                valid &= axis_offsets[None, :] < counts[:, axis, None]
                valid &= axis_indices < n_dom[axis]

                flat_ids += (
                    axis_indices.astype(np.int64, copy=False) * strides[axis]
                )

            # Match the legacy output contract: active block ids are sorted and
            # packed first, followed by -1 padding.
            packed = np.where(valid, flat_ids, int(np.prod(n_dom)))
            packed.sort(axis=1)
            packed = np.where(packed < int(np.prod(n_dom)), packed, -1)

            output[start:stop] = packed.astype(np.int32, copy=False)

        return jnp.asarray(output, dtype=jnp.int32)

    @staticmethod
    def inside_points(
        static_params,
        x_batch,
        *,
        method="auto",
        point_batch_size=131_072,
    ):
        """Padded active-subdomain ids ``takes`` for a batch of ND points.

        Inputs
        ------
        static_params : list[ndarray]
            Output of :meth:`_get_level_params`.
        x_batch : (N, d) array
            Points to classify.
        method : {"auto", "tensor", "bruteforce"}
            ``"tensor"`` forces the fast separable path, ``"bruteforce"`` the
            legacy all-block test, ``"auto"`` tries the fast path and falls back.
        point_batch_size : int
            Host-side batch size of the fast path.

        Outputs
        -------
        (N, kmax) int32 array
            Active subdomain ids per point, sorted and padded with ``-1``.
        """
        method = str(method).strip().lower()

        if method not in ("auto", "tensor", "bruteforce"):
            raise ValueError("method must be 'auto', 'tensor', or 'bruteforce'.")

        if method == "bruteforce":
            return RectangularDecomposition._inside_points_bruteforce(
                static_params,
                x_batch,
            )

        try:
            return RectangularDecomposition._inside_points_tensor_grid(
                static_params,
                x_batch,
                point_batch_size=point_batch_size,
            )
        except ValueError:
            if method == "tensor":
                raise

            # Irregular metadata: keep the behaviour of the legacy lookup.
            return RectangularDecomposition._inside_points_bruteforce(
                static_params,
                x_batch,
            )

    @staticmethod
    def get_inputs_tree(x_batch, static_params, sort=False):
        """Link points to the active subdomain networks.

        Outputs
        -------
        (x_batch, takes)
            Optionally lexicographically sorted by active set, which groups
            points of the same zone together.
        """
        takes = RectangularDecomposition.inside_points(static_params, x_batch)

        if sort:
            sorted_i = np.lexsort(tuple(np.asarray(takes)[:, ::-1].T))
            x_batch = x_batch[sorted_i]
            takes = takes[sorted_i]

        return x_batch, takes

    # ------------------------------------------------------------------
    # Visualisation (delegates to fbpinn_sparse_gn.plotting)
    # ------------------------------------------------------------------

    @staticmethod
    def plot(dd_params, X_train, active=None, create_fig=True):
        """Visualise a two- or three-dimensional decomposition.

        Thin delegate to :func:`fbpinn_sparse_gn.plotting.plot_decomposition`,
        kept here so existing calls keep working.
        """
        from .plotting import plot_decomposition

        return plot_decomposition(
            dd_params,
            X_train,
            active=active,
            create_fig=create_fig,
        )


def build_decomposition(n_dom, overlap_ratio, dim=None):
    """Centres, widths and static metadata of a uniform overlapping partition.

    This is the exact construction used in every ablation notebook, lifted out
    of them so that all experiments share one definition.  The small ``0.001``
    offsets place the outermost window centres slightly outside ``[0, 1]`` so
    that the partition of unity covers the closed domain.

    Inputs
    ------
    n_dom : sequence[int]
        Number of subdomains per coordinate direction.
    overlap_ratio : float
        Overlap ratio ``delta > 1``.
    dim : int, optional
        Spatial dimension; inferred from ``n_dom`` when omitted.

    Outputs
    -------
    subdomain_xs, subdomain_ws : list[ndarray]
        Centres and widths per coordinate direction.
    ps : list[ndarray]
        Static metadata ``[xmins, xmaxs, wmins, wmaxs]``.
    static_params : (m, 2*d) jax array
        ``[xmin, xmax]`` concatenated, the form consumed by ``norm_fn`` and
        ``window_fn``.
    """
    n_dom = np.asarray(n_dom)
    dim = len(n_dom) if dim is None else int(dim)
    overlap_ratio = float(overlap_ratio)

    # Centre range chosen so that neighbouring windows overlap by `delta`.
    a1 = overlap_ratio / 2.0 / (overlap_ratio - 1.0 + n_dom) - 0.001
    b1 = 1.0 - a1 + 0.001

    subdomain_xs = [
        np.linspace(float(a1[d]), float(b1[d]), int(n_dom[d])) for d in range(dim)
    ]
    subdomain_ws = RectangularDecomposition.get_subdomain_ws(
        subdomain_xs, overlap_ratio
    )

    ps = RectangularDecomposition._get_level_params(
        subdomain_xs, subdomain_ws, unnorm=(0.0, 1.0)
    )
    static_params = jnp.concatenate(
        [jnp.asarray(ps[0]), jnp.asarray(ps[1])], axis=1
    )

    return subdomain_xs, subdomain_ws, ps, static_params
