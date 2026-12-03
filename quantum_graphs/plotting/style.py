#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure conventions, style and axis helpers shared by every plotting method.

The contract of every plotting method of the package::

    fig, ax = graph.plot_xxx(..., ax=None)    # multi-panel figures: axs=None

* ``ax`` given: draw into it (its figure is returned); otherwise a new figure
  is created, its size scaled from ``rcParams["figure.figsize"]``.
* Returns ``(fig, ax)`` (``(fig, axs)`` for several panels), animations
  their ``FuncAnimation``.
* Never ``plt.show()``, ``plt.close()`` or ``savefig``: the caller decides
  (``plt.show()``, ``fig.savefig(graph.figure_path("name.pdf"))``).
* No hard-coded font or tick sizes: they come from matplotlib's rcParams.
  ``paper_style()`` (context manager) or ``plt.style.use(PAPER_RC)`` gives the
  large fonts and long inward ticks of the paper figures.
* The data behind a figure come from a public computing method
  (``unfolded_spectrum``, ``sigma2``, ``length_spectrum``, ``evolve_rho``...).
"""

import contextlib

import matplotlib as mpl
import numpy as np
from matplotlib.ticker import (
    AutoMinorLocator,
    MaxNLocator,
    NullLocator,
    FixedLocator,
    FixedFormatter,
)

# ---------------------------------------------------------------------------
# Physical / display constants
# ---------------------------------------------------------------------------
C_UM_THz = 299.792458          # c so that f[THz] = C_UM_THz / lambda[µm]


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

#: rcParams of the paper figures (large text, long inward ticks, 10 x 8 in).
PAPER_RC = {
    "figure.figsize": (10.0, 8.0),
    "axes.labelsize": 22,
    "axes.titlesize": 20,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 18,
    "xtick.major.size": 10,
    "ytick.major.size": 10,
    "xtick.minor.size": 5,
    "ytick.minor.size": 5,
    "xtick.major.width": 2,
    "ytick.major.width": 2,
    "xtick.minor.width": 1.5,
    "ytick.minor.width": 1.5,
}


@contextlib.contextmanager
def paper_style(rc=None):
    """Context manager: the paper figure style ``PAPER_RC``, updated with the
    rcParams dict ``rc`` (e.g. ``paper_style({"figure.figsize": (6, 5)})``)."""
    with mpl.rc_context({**PAPER_RC, **(rc or {})}):
        yield


def new_axes(ax=None, scale=(1.0, 1.0), **subplots_kw):
    """``(fig, ax, created)``: the figure of ``ax`` (an Axes or a sequence of
    Axes) when given, else a new ``plt.subplots(**subplots_kw)`` whose size is
    ``scale`` x ``rcParams["figure.figsize"]``."""
    if ax is not None:
        first = np.ravel(np.asarray(ax, dtype=object))[0]
        return first.figure, ax, False
    import matplotlib.pyplot as plt
    w, h = mpl.rcParams["figure.figsize"]
    fig, ax = plt.subplots(figsize=(scale[0] * w, scale[1] * h), **subplots_kw)
    return fig, ax, True


def check_axes(axs, n, what):
    """``axs`` as a list of ``n`` Axes (ValueError otherwise)."""
    axs = list(np.ravel(np.asarray(axs, dtype=object)))
    if len(axs) != n:
        raise ValueError(f"{what} needs {n} axes, got {len(axs)}.")
    return axs


def box_ticks(ax):
    """Inward major and minor ticks on the four sides of ``ax`` (sizes from rcParams)."""
    ax.minorticks_on()
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)


# ---------------------------------------------------------------------------
# Wavelength ↔ frequency converters
# ---------------------------------------------------------------------------

def lambda_to_freq(lam_um):
    """λ (µm) → frequency (THz).  Returns inf where lam_um == 0."""
    lam_um = np.asarray(lam_um, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return C_UM_THz / lam_um


def freq_to_lambda(freq_thz):
    """Frequency (THz) → λ (µm).  Returns inf where freq_thz == 0."""
    freq_thz = np.asarray(freq_thz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return C_UM_THz / freq_thz


# ---------------------------------------------------------------------------
# Tick / axis helpers
# ---------------------------------------------------------------------------

def regular_major_locator():
    """4–6 major ticks at 1, 2, 2.5 or 5 × 10ⁿ."""
    return MaxNLocator(nbins=6, min_n_ticks=4, steps=[1, 2, 2.5, 5, 10])


def set_regular_major_minor(axis_obj, with_minor=True):
    """Regular major ticks on ``axis_obj`` and one minor tick between them."""
    axis_obj.set_major_locator(regular_major_locator())
    if with_minor:
        axis_obj.set_minor_locator(AutoMinorLocator(2))
    else:
        axis_obj.set_minor_locator(NullLocator())


def configure_y_axis(ax, ylabel=None):
    """Label and inward ticks (both sides) of a linear y axis."""
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    set_regular_major_minor(ax.yaxis, with_minor=True)
    ax.tick_params(axis="y", which="both", left=True, right=True, direction="in")


def configure_phase_y_axis_pi(ax, ylabel=None):
    """y axis of a phase: ticks at multiples of π/2 on [−π, π]."""
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    phase_ticks  = [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi]
    phase_labels = [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]
    ax.yaxis.set_major_locator(FixedLocator(phase_ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(phase_labels))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-1.05 * np.pi, 1.05 * np.pi)
    ax.tick_params(axis="y", which="major", left=True, right=True, direction="in")
    ax.tick_params(axis="y", which="minor", left=False, right=False)


def configure_primary_x_axis(ax, show_bottom=True, show_top=False, labelbottom=True,
                             xlabel=None):
    """Label and inward ticks of the bottom x axis (optionally mirrored on top)."""
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    set_regular_major_minor(ax.xaxis, with_minor=True)
    ax.tick_params(axis="x", which="major", bottom=show_bottom, top=show_top,
                   direction="in", labelbottom=labelbottom, labeltop=False)
    ax.tick_params(axis="x", which="minor", bottom=show_bottom, top=show_top,
                   direction="in")


def add_secondary_top_axis(ax, choice, set_label=True, labelpad=14):
    """Add a secondary x-axis (wavelength ↔ frequency)."""
    if choice == "wavelength":
        secax = ax.secondary_xaxis("top", functions=(lambda_to_freq, freq_to_lambda))
    else:
        secax = ax.secondary_xaxis("top", functions=(freq_to_lambda, lambda_to_freq))
    if set_label:
        top_label = "Frequency (THz)" if choice == "wavelength" else "Wavelength (µm)"
        secax.set_xlabel(top_label, labelpad=labelpad)
    secax.xaxis.set_major_locator(regular_major_locator())
    secax.xaxis.set_minor_locator(NullLocator())
    secax.tick_params(axis="x", which="major", top=True, bottom=False, direction="in",
                      labeltop=True)
    secax.tick_params(axis="x", which="minor", top=False, bottom=False)
    return secax


def set_x_limits(ax, choice, lmin, lmax):
    """x limits of the window (lmin, lmax) in µm, on a wavelength or frequency axis."""
    if choice == "wavelength":
        ax.set_xlim(lmin, lmax)
    else:
        ax.set_xlim(lambda_to_freq(lmax), lambda_to_freq(lmin))


def break_wrapped_phase_curve(x, phi, jump_threshold=np.pi):
    """Insert NaN between samples whose phase jumps by more than ``jump_threshold``
    (the 2π wraps), so that a wrapped phase is drawn without vertical lines."""
    x   = np.asarray(x, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if x.size <= 1:
        return x, phi
    x_out   = [x[0]]
    phi_out = [phi[0]]
    for i in range(1, len(x)):
        if np.abs(phi[i] - phi[i - 1]) > jump_threshold:
            x_out.append(np.nan)
            phi_out.append(np.nan)
        x_out.append(x[i])
        phi_out.append(phi[i])
    return np.asarray(x_out), np.asarray(phi_out)


def format_bottom_xlabel(choice):
    """Bottom x label of a wavelength or frequency axis."""
    return "Wavelength (µm)" if choice == "wavelength" else "Frequency (THz)"


def validate_x_axis(choice):
    """'wavelength' or 'frequency' (case-insensitive), else ValueError."""
    choice = str(choice).lower()
    if choice not in ("wavelength", "frequency"):
        raise ValueError("`x_axis` must be either 'wavelength' or 'frequency'.")
    return choice
