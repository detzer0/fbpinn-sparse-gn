"""Figures: decompositions, convergence histories and field comparisons.

Everything here is presentation only -- no figure function touches the solver
state.  :data:`PUBLICATION_RC` is the matplotlib style used for the figures in
the paper, applied through ``mpl.rc_context`` so it never leaks into a user's
global settings.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.collections as mcoll
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .decomposition import Cycle

__all__ = [
    "PUBLICATION_RC",
    "OVERLAP_COLORS",
    "OVERLAP_MARKERS",
    "plot_decomposition",
    "plot_loss_and_error",
    "positive_log_limits",
    "configure_log_axis",
    "iteration_formatter",
    "assign_series_styles",
    "plot_convergence_grid",
]


# ======================================================================
# Style
# ======================================================================

PUBLICATION_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "lines.solid_capstyle": "round",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

# Fixed colours for the overlap ratios used in the paper, so the same delta is
# the same colour in every figure.
OVERLAP_COLORS = {1.2: "#B2182B", 1.6: "#2166AC", 2.0: "#000000"}
OVERLAP_MARKERS = {1.2: "o", 1.6: "s", 2.0: "D"}

_EXTRA_COLORS = ["#1B7837", "#762A83", "#E08214", "#4D4D4D", "#35978F"]
_EXTRA_MARKERS = ["^", "v", "P", "X", "h"]


def assign_series_styles(values, colors=None, markers=None):
    """Colour and marker per series, extending the fixed palette as needed.

    Inputs
    ------
    values : sequence
        Series keys, typically overlap ratios or preconditioner names.
    colors, markers : dict, optional
        Starting palettes; default to :data:`OVERLAP_COLORS` and
        :data:`OVERLAP_MARKERS`.

    Outputs
    -------
    (colors, markers) : dict, dict
        Complete palettes covering every value.
    """
    colors = dict(OVERLAP_COLORS if colors is None else colors)
    markers = dict(OVERLAP_MARKERS if markers is None else markers)

    unknown = [v for v in values if v not in colors]

    for index, value in enumerate(unknown):
        colors[value] = _EXTRA_COLORS[index % len(_EXTRA_COLORS)]
        markers[value] = _EXTRA_MARKERS[index % len(_EXTRA_MARKERS)]

    return colors, markers


# ======================================================================
# Decomposition
# ======================================================================


def plot_decomposition(dd_params, X_train, active=None, create_fig=True):
    """Draw subdomain supports and the collocation cloud, in 2D or 3D.

    Inputs
    ------
    dd_params : list[ndarray]
        ``[xmins, xmaxs, ...]`` from ``_get_level_params``.
    X_train : (N, d) array
        Collocation points; 3D plots subsample to 10,000 points.
    active : array-like, optional
        Subset of subdomains to draw, as ids or as a boolean mask.
    create_fig : bool, optional
        Create a new figure, or draw into the current one.

    Outputs
    -------
    (fig, ax)
    """
    xmins, xmaxs, *_ = dd_params
    xmins = np.asarray(xmins)
    xmaxs = np.asarray(xmaxs)
    X_train = np.asarray(X_train)

    m, dim = xmins.shape

    if active is None:
        active_ids = np.arange(m)
    else:
        active_array = np.asarray(active)

        if active_array.dtype == bool:
            active_ids = np.flatnonzero(active_array)
        else:
            active_ids = active_array.astype(int).reshape(-1)

    colors = Cycle(
        [
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red",
            "tab:purple",
            "tab:brown",
            "tab:pink",
            "tab:gray",
            "tab:olive",
            "tab:cyan",
        ]
    )

    if dim == 2:
        fig = plt.figure(figsize=(6, 6)) if create_fig else plt.gcf()
        ax = fig.gca()

        vertices = np.empty((len(active_ids), 4, 2))

        for local_id, subdomain_id in enumerate(active_ids):
            xmin = xmins[subdomain_id]
            xmax = xmaxs[subdomain_id]
            vertices[local_id] = np.array(
                [
                    [xmin[0], xmin[1]],
                    [xmax[0], xmin[1]],
                    [xmax[0], xmax[1]],
                    [xmin[0], xmax[1]],
                ]
            )

        facecolors = [colors[i] for i in active_ids]
        polys = mcoll.PolyCollection(
            list(vertices),
            alpha=0.25,
            facecolors=facecolors,
            linewidths=1.5,
            linestyles="-",
            edgecolors=facecolors,
        )
        ax.add_collection(polys)

        ax.scatter(X_train[:, 0], X_train[:, 1], alpha=0.5, color="k", s=1)

        global_min, global_max = xmins.min(0), xmaxs.max(0)
        margin = 0.05 * (global_max - global_min)
        ax.set_xlim(global_min[0] - margin[0], global_max[0] + margin[0])
        ax.set_ylim(global_min[1] - margin[1], global_max[1] + margin[1])
        ax.set_xlabel(0)
        ax.set_ylabel(1)
        ax.set_aspect("equal")

        return fig, ax

    if dim == 3:
        fig = plt.figure(figsize=(7, 7)) if create_fig else plt.gcf()
        ax = fig.add_subplot(111, projection="3d")

        for subdomain_id in active_ids:
            xmin = xmins[subdomain_id]
            xmax = xmaxs[subdomain_id]
            x0, y0, z0 = xmin
            x1, y1, z1 = xmax

            vertices = np.array(
                [
                    [x0, y0, z0],
                    [x1, y0, z0],
                    [x1, y1, z0],
                    [x0, y1, z0],
                    [x0, y0, z1],
                    [x1, y0, z1],
                    [x1, y1, z1],
                    [x0, y1, z1],
                ]
            )
            faces = [
                vertices[[0, 1, 2, 3]],
                vertices[[4, 5, 6, 7]],
                vertices[[0, 1, 5, 4]],
                vertices[[2, 3, 7, 6]],
                vertices[[1, 2, 6, 5]],
                vertices[[0, 3, 7, 4]],
            ]

            color = colors[subdomain_id]
            collection = Poly3DCollection(
                faces,
                facecolors=color,
                edgecolors=color,
                linewidths=0.4,
                alpha=0.05,
            )
            ax.add_collection3d(collection)

        if X_train.size:
            if X_train.shape[0] > 10000:
                ids = np.linspace(0, X_train.shape[0] - 1, 10000, dtype=int)
                points = X_train[ids]
            else:
                points = X_train

            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                alpha=0.25,
                color="k",
                s=1,
            )

        global_min, global_max = xmins.min(0), xmaxs.max(0)
        margin = 0.05 * (global_max - global_min)
        ax.set_xlim(global_min[0] - margin[0], global_max[0] + margin[0])
        ax.set_ylim(global_min[1] - margin[1], global_max[1] + margin[1])
        ax.set_zlim(global_min[2] - margin[2], global_max[2] + margin[2])
        ax.set_xlabel(0)
        ax.set_ylabel(1)
        ax.set_zlabel(2)
        ax.set_box_aspect(global_max - global_min)

        return fig, ax

    raise NotImplementedError("plot currently supports only 2D and 3D")


# ======================================================================
# Convergence histories
# ======================================================================


def plot_loss_and_error(loss_val, error_u):
    """Quick two-panel loss and relative-error history of a single run."""
    iters = np.arange(len(loss_val))

    plt.figure(figsize=(9, 4))

    # Colourblind-friendly palette.
    loss_color = "#0072B2"
    error_color = "#D55E00"

    plt.subplot(1, 2, 1)
    plt.plot(iters, loss_val, color=loss_color, label="Loss", linewidth=2)
    plt.scatter(
        iters[::50],
        np.array(loss_val)[::50],
        color=loss_color,
        marker="o",
        s=50,
        label=None,
    )
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Loss vs Iteration (GN)")
    plt.yscale("log")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(iters, error_u, color=error_color, label="L2 Error", linewidth=2)
    plt.scatter(
        iters[::50],
        np.array(error_u)[::50],
        color=error_color,
        marker="s",
        s=50,
        label=None,
    )
    plt.xlabel("Iteration")
    plt.ylabel("L2 Error")
    plt.title("Error vs Iteration (GN)")
    plt.yscale("log")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()


def positive_log_limits(arrays):
    """Shared log-axis limits covering every positive finite value."""
    values = []

    for array in arrays:
        array = np.asarray(array, dtype=float)
        array = array[np.isfinite(array) & (array > 0.0)]

        if array.size:
            values.append(array)

    if not values:
        return 1.0e-8, 1.0

    values = np.concatenate(values)
    low, high = np.log10(values.min()), np.log10(values.max())

    # Keep a minimum span so a flat curve does not fill the whole panel.
    span = max(high - low, 0.35)
    mid = 0.5 * (low + high)
    low, high = mid - 0.5 * span, mid + 0.5 * span
    pad = 0.055 * span

    return 10.0 ** (low - pad), 10.0 ** (high + pad)


def configure_log_axis(axis, limits):
    """Decade major ticks and unlabelled minor ticks on a log ordinate."""
    axis.set_yscale("log", nonpositive="mask")
    axis.set_ylim(limits)
    axis.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
    axis.yaxis.set_minor_locator(
        mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100)
    )
    axis.yaxis.set_minor_formatter(mticker.NullFormatter())


def iteration_formatter(max_iteration):
    """Abbreviate long iteration axes as ``0, 10k, 20k, ...``."""
    if max_iteration >= 10_000:
        return mticker.FuncFormatter(
            lambda value, _: "0" if value == 0 else f"{value / 1000:g}k"
        )

    return mticker.ScalarFormatter()


def plot_convergence_grid(
    curves,
    *,
    row_keys,
    column_specs,
    series_keys,
    row_labels=None,
    series_labels=None,
    colors=None,
    markers=None,
    suptitle=None,
    share_y_across_rows=True,
    figsize_per_row=2.7,
):
    """Row-by-metric convergence grid, the layout used throughout the paper.

    Rows are optimisers or solvers, columns are metrics, and one curve per
    series (overlap ratio, preconditioner, ...) is drawn in each panel.

    Inputs
    ------
    curves : callable
        ``curves(row_key, series_key, column_index) -> (x, y)``.  Return empty
        arrays for a missing combination.
    row_keys : sequence
        One row per key.
    column_specs : sequence[dict]
        Per column: ``title``, ``xlabel`` and optional ``integer_x``,
        ``limits_from`` (the column index whose data sets the shared ordinate)
        and ``series_keys`` (series for this column only, overriding the
        global list -- used when the left panel shows residual norms and the
        others show errors).
    series_keys : sequence
        Curves drawn in every panel, unless a column overrides them.
    row_labels : dict, optional
        Rotated label drawn beside each row.
    series_labels : dict, optional
        Legend labels; defaults to ``str(key)``.
    colors, markers : dict, optional
        Palettes; completed by :func:`assign_series_styles`.
    suptitle : str, optional
        Figure title.
    share_y_across_rows : bool, optional
        Use one ordinate range per column, so rows are directly comparable.
    figsize_per_row : float, optional
        Height contributed by one row, in inches.

    Outputs
    -------
    (fig, axes)
    """
    row_labels = row_labels or {}
    series_labels = series_labels or {}
    n_columns = len(column_specs)

    # Series may differ per column; style every key that appears anywhere.
    column_series = [
        tuple(spec.get("series_keys", series_keys)) for spec in column_specs
    ]
    all_series = list(series_keys)

    for keys in column_series:
        all_series.extend(k for k in keys if k not in all_series)

    colors, markers = assign_series_styles(all_series, colors, markers)

    # --- Shared ordinate limits per column (and optionally per row) ---
    limits = {}

    for column_index, spec in enumerate(column_specs):
        source = spec.get("limits_from", column_index)
        source_series = column_series[source]

        for row_key in row_keys:
            key = column_index if share_y_across_rows else (row_key, column_index)

            if key in limits:
                continue

            group = row_keys if share_y_across_rows else [row_key]
            arrays = [
                curves(name, series_key, source)[1]
                for name in group
                for series_key in source_series
            ]
            limits[key] = positive_log_limits(arrays)

    n_rows = len(row_keys)

    with mpl.rc_context(PUBLICATION_RC):
        fig, axes = plt.subplots(
            n_rows,
            n_columns,
            figsize=(3.6 * n_columns, figsize_per_row * n_rows + 1.75),
            squeeze=False,
        )
        fig.subplots_adjust(
            left=0.125,
            right=0.985,
            bottom=0.060 if n_rows > 2 else 0.11,
            top=0.885 if n_rows > 2 else 0.835,
            wspace=0.28,
            hspace=0.42,
        )

        for row_index, row_key in enumerate(row_keys):
            max_iteration = 0.0

            for series_key in column_series[0]:
                x, _ = curves(row_key, series_key, 0)

                if x.size:
                    max_iteration = max(max_iteration, float(np.max(x)))

            for column_index, spec in enumerate(column_specs):
                axis = axes[row_index, column_index]
                axis.set_box_aspect(0.78)

                for series_key in column_series[column_index]:
                    x, y = curves(row_key, series_key, column_index)

                    if x.size == 0:
                        continue

                    color = colors[series_key]
                    axis.plot(
                        x,
                        y,
                        color=color,
                        linewidth=1.65,
                        linestyle="-",
                        marker=markers[series_key],
                        markersize=3.6,
                        markerfacecolor=color,
                        markeredgecolor="white",
                        markeredgewidth=0.35,
                        markevery=max(1, int(np.ceil(x.size / 11))),
                        zorder=3,
                    )

                key = (
                    column_index
                    if share_y_across_rows
                    else (row_key, column_index)
                )
                configure_log_axis(axis, limits[key])

                axis.tick_params(axis="both", labelleft=True, labelbottom=True)
                axis.xaxis.set_major_locator(
                    mticker.MaxNLocator(
                        nbins=6, integer=bool(spec.get("integer_x", False))
                    )
                )

                if spec.get("integer_x", False):
                    axis.xaxis.set_major_formatter(
                        iteration_formatter(max_iteration)
                    )

                axis.set_axisbelow(True)
                axis.grid(
                    True,
                    which="major",
                    color="#D4D4D4",
                    linewidth=0.55,
                    alpha=0.75,
                )
                axis.grid(False, which="minor")

                for spine in axis.spines.values():
                    spine.set_color("#333333")
                    spine.set_linewidth(0.75)

                if row_index == 0:
                    axis.set_title(spec["title"], pad=8)

                axis.set_xlabel(spec.get("xlabel", ""), labelpad=5)

            if row_key in row_labels:
                position = axes[row_index, 0].get_position()
                fig.text(
                    0.030,
                    0.5 * (position.y0 + position.y1),
                    row_labels[row_key],
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=11,
                    fontweight="semibold",
                    color="#222222",
                )

        if suptitle:
            fig.suptitle(suptitle, x=0.5, y=0.992, fontsize=15, fontweight="semibold")

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=colors[key],
                linewidth=1.7,
                marker=markers[key],
                markersize=4.5,
                markerfacecolor=colors[key],
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=series_labels.get(key, str(key)),
            )
            for key in all_series
        ]
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.958 if n_rows > 2 else 0.935),
            ncol=min(len(all_series), 4),
            columnspacing=1.8,
            handlelength=2.4,
            handletextpad=0.55,
            borderaxespad=0.0,
            frameon=False,
        )

    return fig, axes
