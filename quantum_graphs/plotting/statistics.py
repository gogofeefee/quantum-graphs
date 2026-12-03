"""
Spectral-statistics plots of any spectrum, with the random-matrix curves:
nearest-neighbour spacing distribution (``plot_nnsd``), number variance
(``plot_number_variance``) and spectral rigidity (``plot_spectral_rigidity``).

They take the computed statistics, e.g. of measured or unfolded levels::

    x = qg.stats.unfold(k, weyl)                    # or graph.unfolded_spectrum()
    fig, ax = plot_nnsd(np.diff(x))
    fig, ax = plot_number_variance(*qg.stats.number_variance(x, 0.2, 10))

The graph methods ``plot_nnsd``, ``plot_number_variance`` and
``plot_spectral_rigidity`` select and unfold the levels, then call these.
``ensembles`` lists the curves among 'poissonian', 'goe', 'gue', 'gse'.
Conventions (``ax=``, returns ``(fig, ax)``, nothing shown or saved):
:mod:`quantum_graphs.plotting.style`.
"""

import numpy as np

from ..stats.rmt import delta3_rmt, nnsd, sigma2_rmt
from .style import box_ticks, new_axes

ENSEMBLE_LABELS = {"poissonian": "Poisson", "goe": "GOE", "gue": "GUE", "gse": "GSE"}
DEFAULT_STYLES = ["r-", "b-.", "g--", "orange", "purple"]
DEFAULT_ENSEMBLES = ("poissonian", "goe")


def _label(name):
    return ENSEMBLE_LABELS.get(name.lower(), name.upper())


def plot_nnsd(spacings, ensembles=DEFAULT_ENSEMBLES, width=0.1, xlim=None, cumulative=False,
              yscale="linear", color_list=None, ax=None):
    """
    Histogram of the unfolded nearest-neighbour spacings ``spacings`` (density,
    bins of ``width`` on ``xlim``) with the random-matrix P(s); with
    ``cumulative`` the empirical cumulative distribution (squares) and the
    cumulative curves instead.

    Parameters
    ----------
    spacings : array        Unfolded spacings (mean 1).
    ensembles : list        Curves among 'poissonian', 'goe', 'gue', 'gse'.
    width : float           Histogram bin width.
    xlim : tuple or None    x range (default (0, max spacing)); the histogram is normalised on it.
    cumulative : bool
    yscale : 'linear' or 'log'
    color_list : list or None   Matplotlib format strings of the curves.
    ax : Axes or None

    Returns
    -------
    fig, ax
    """
    spacings = np.asarray(spacings, dtype=float)
    ensembles = list(ensembles or [])
    color_list = color_list or DEFAULT_STYLES
    if xlim is None:
        xlim = (0.0, float(np.max(spacings)) if spacings.size else 1.0)
    s_vals = np.linspace(xlim[0], xlim[1], 1000)
    fig, ax, created = new_axes(ax)

    if cumulative:
        s_sorted = np.sort(spacings)
        ax.scatter(s_sorted, np.arange(1, s_sorted.size + 1) / max(s_sorted.size, 1),
                   marker="s", edgecolor="black", facecolor="none", s=30, linewidths=2, zorder=2)
        ds = s_vals[1] - s_vals[0]
        for i, name in enumerate(ensembles):
            ax.plot(s_vals, np.cumsum(nnsd(s_vals, name)) * ds,
                    color_list[i % len(color_list)], lw=2, label=_label(name))
        ax.set_ylabel(r"Cumulative $P(s)$")
        ax.set_ylim(0, 1.1)
        legend_loc = "lower right"
    else:
        bins = np.arange(xlim[0], xlim[1] + width, width)
        if bins.size < 2:
            bins = np.array([xlim[0], xlim[1]])
        hist_values, bin_edges = np.histogram(spacings, bins=bins, density=True)
        ax.step(bin_edges[1:], hist_values, where="pre", color="black", linewidth=2)
        if hist_values.size > 0:
            ax.plot([bins[0], min(bins[0] + width, xlim[1])], [hist_values[0]] * 2,
                    "-", lw=2, color="black")
        for i, name in enumerate(ensembles):
            ax.plot(s_vals, nnsd(s_vals, name), color_list[i % len(color_list)], lw=2,
                    label=_label(name))
        ax.set_ylabel(r"$P(s)$")
        ymax = float(np.max(hist_values)) if hist_values.size else 1.0
        if ensembles:
            ymax = max(ymax, max(float(np.max(nnsd(s_vals, n))) for n in ensembles))
        ax.set_yscale(yscale)
        if yscale == "log":
            positive = hist_values[hist_values > 0]
            ymin = max(1e-4, float(np.min(positive)) * 0.5) if positive.size else 1e-4
            ax.set_ylim(ymin, max(ymax * 1.8, 1e-9))
        else:
            ax.set_ylim(0.0, max(ymax * 1.05, 1e-9))
        legend_loc = "upper right"

    ax.set_xlabel("Spacing $s$")
    ax.set_xlim(xlim)
    if ensembles:
        ax.legend(loc=legend_loc)
    box_ticks(ax)
    if created:
        fig.tight_layout()
    return fig, ax


def _plot_long_range(L, values, rmt, ylabel, ensembles, L_max, color_list, ax):
    L = np.asarray(L, dtype=float)
    values = np.asarray(values, dtype=float)
    ensembles = list(ensembles or [])
    color_list = color_list or DEFAULT_STYLES
    L_max = float(np.max(L)) if L_max is None else float(L_max)
    fig, ax, created = new_axes(ax)
    L_plot = np.linspace(0.0, L_max, 1000)
    ax.scatter(L, values, edgecolor="black", facecolor="white", s=60, linewidth=1.5, zorder=1)
    ymax = max([float(np.max(values)) if values.size else 0.0]
               + [float(np.max(rmt(L_plot, n))) for n in ensembles
                  if n.lower() != "poissonian"]) * 1.05
    for i, name in enumerate(ensembles):
        ax.plot(L_plot, rmt(L_plot, name), color_list[i % len(color_list)], lw=2,
                label=_label(name))
    ax.set_xlabel("Interval length $L$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.0, L_max)
    ax.set_ylim(0.0, max(ymax, 0.1))
    if ensembles:
        ax.legend(loc="lower right")
    box_ticks(ax)
    if created:
        fig.tight_layout()
    return fig, ax


def plot_number_variance(L, sigma2, ensembles=DEFAULT_ENSEMBLES, L_max=None, color_list=None,
                         ax=None):
    """
    Number variance Σ²(L) (open circles, e.g. from
    :func:`quantum_graphs.stats.number_variance`) with the random-matrix
    curves on [0, ``L_max``] (default max L).

    Returns
    -------
    fig, ax
    """
    return _plot_long_range(L, sigma2, sigma2_rmt, r"$\Sigma^2(L)$", ensembles, L_max,
                            color_list, ax)


def plot_spectral_rigidity(L, delta3, ensembles=DEFAULT_ENSEMBLES, L_max=None, color_list=None,
                           ax=None):
    """
    Spectral rigidity Δ₃(L) (open circles, e.g. from
    :func:`quantum_graphs.stats.spectral_rigidity`) with the random-matrix
    curves on [0, ``L_max``] (default max L).

    Returns
    -------
    fig, ax
    """
    return _plot_long_range(L, delta3, delta3_rmt, r"$\Delta_3(L)$", ensembles, L_max,
                            color_list, ax)
