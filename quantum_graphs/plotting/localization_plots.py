"""
LocalizationPlotsMixin — ``plot_entropy`` and ``plot_ipr`` of closed and open
graphs, and the bond-intensity figure of one mode (``plot_bond_intensity``).

The graph class provides ``mode_localization(wavelength_range)`` → (k, S_norm,
IPR) per mode, sorted by Re k: levels of a closed graph, resonances of an open
one. Entropy and IPR are computed per bond, on the eigenspace projector for a
degenerate mode (:mod:`quantum_graphs.stats.localization`).
"""

import numpy as np

from ..core.config import log
from .drawing import add_colorbar, draw_bond_values, draw_vertices, finish_axes, vertex_radius
from .style import box_ticks, new_axes


def moving_average(y, window):
    """Centred moving average over an odd window of at least 3 points (edges
    padded with the end values), or None if ``y`` is too short."""
    if y.size < 3:
        return None
    w = max(int(window), 3)
    if w % 2 == 0:
        w += 1
    if w > y.size:
        w = y.size if y.size % 2 == 1 else y.size - 1
        if w < 3:
            return None
    pad = w // 2
    return np.convolve(np.pad(y, (pad, pad), mode="edge"), np.ones(w) / w, mode="valid")


def select_modes(k, wavelength_range):
    """Mask of the finite modes whose wavelength 2π/Re k lies in ``wavelength_range``."""
    k_re = np.real(np.asarray(k))
    keep = np.isfinite(k_re)
    if wavelength_range is not None:
        lam_min, lam_max = wavelength_range
        with np.errstate(divide="ignore"):
            lam = 2 * np.pi / k_re
        keep &= (lam >= lam_min) & (lam <= lam_max)
    return keep


def plot_bond_intensity(graph, vec, title, cmap=None, ax=None):
    """One mode drawn into ``ax`` (new figure if None): each bond coloured by
    its intensity |a+|² + |a-|² (normalised to the maximum), with the vertices
    and a colour bar. Returns ``(fig, ax)``."""
    rho = graph.bond_intensities(vec)
    rho_max = np.max(rho) if rho.size else 0.0
    paths = graph.bond_paths
    fig, ax, created = new_axes(ax)
    edges = draw_bond_values(ax, paths, rho / rho_max if rho_max > 0 else rho, cmap=cmap)
    draw_vertices(ax, graph.topology, vertex_radius(paths))
    add_colorbar(ax, edges, "Energy Density")
    ax.set_title(title)
    finish_axes(ax, paths)
    if created:
        fig.tight_layout(pad=3.0)
    return fig, ax


class LocalizationPlotsMixin:
    """plot_entropy and plot_ipr from the class's ``mode_localization``."""

    def plot_entropy(self, wavelength_range=None, x="kL", show_smooth=False, smooth_window=11,
                     show_mean_hline=True, ax=None):
        """
        Normalised Shannon entropy S_norm = S / ln N_b of every mode (data:
        ``mode_localization``), vs Re(k)·L_tot (``x="kL"``) or mode index
        (``x="index"``).

        Parameters
        ----------
        wavelength_range : (float, float) or None
            Restrict to the modes in this window (µm).
        x : {"kL", "index"}
        show_smooth : bool       Overlay a moving average over ``smooth_window`` modes.
        show_mean_hline : bool   Red dashed line at the mean.
        ax : Axes or None

        Returns
        -------
        fig, ax
        """
        k, S_norm, _ = self.mode_localization(wavelength_range)
        return self._plot_mode_measure(
            k, S_norm, "entropy", r"$S_{\rm norm}$", r"S_{\rm norm}", wavelength_range, x,
            show_smooth, smooth_window, show_mean_hline, ax,
            hlines=((0.0, "-."), (1.0, "-.")), ylim=(-0.03, 1.03))

    def plot_ipr(self, wavelength_range=None, x="kL", show_smooth=False, smooth_window=20,
                 show_mean_hline=True, ax=None):
        """
        Inverse participation ratio I = N_b · Σ p_b² of every mode (data:
        ``mode_localization``), vs Re(k)·L_tot or mode index; the dashed line
        I = 2 is the value of a random (Gaussian) real vector.

        Parameters and returns: as ``plot_entropy``.
        """
        k, _, ipr = self.mode_localization(wavelength_range)
        return self._plot_mode_measure(
            k, ipr, "ipr", r"$IPR$", "I", wavelength_range, x,
            show_smooth, smooth_window, show_mean_hline, ax,
            hlines=((2.0, "--"),), ylim=None)

    def _plot_mode_measure(self, k, values, name, ylabel, symbol, wavelength_range, x,
                           show_smooth, smooth_window, show_mean_hline, ax, hlines, ylim):
        if x not in ("kL", "index"):
            raise ValueError("x must be 'kL' or 'index'.")
        if values.size == 0:
            raise ValueError(f"No mode for the {name} plot.")
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if values.size >= 2 else 0.0
        if wavelength_range is None:
            title_range = ""
        else:
            lam_min, lam_max = wavelength_range
            title_range = fr"   ($\lambda \in [{lam_min:.3f},\,{lam_max:.3f}]\,\mu m$)"
        log(f"⟨{'S_norm' if name == 'entropy' else 'IPR'}⟩ = {mean:.6f} ± {std:.6f}   "
            f"(N={values.size})")

        smooth = moving_average(values, smooth_window) if show_smooth else None
        if ylim is None:
            lo, hi = float(np.min(values)), float(np.max(values))
            pad = 0.05 * (hi - lo) if hi > lo else 0.1
            ylim = (max(0.0, lo - pad), hi + pad)
        if x == "kL":
            xv = np.real(k) * self.total_length
            xlabel = (r"$\mathrm{Re}(k)\,L_{\rm tot}$" if np.iscomplexobj(k)
                      else r"$k\,L_{\rm tot}$")
        else:
            xv, xlabel = np.arange(values.size), "Mode index"

        fig, ax, created = new_axes(ax)
        ax.plot(xv, values, "ko-", markersize=5, linewidth=1)
        for y, style in hlines:
            ax.axhline(y, color="black", linestyle=style, linewidth=1.5)
        if show_mean_hline:
            ax.axhline(mean, color="red", linestyle="--", linewidth=1.5)
        if smooth is not None:
            ax.plot(xv, smooth, "b-", linewidth=2)
        ax.set_title(fr"$\langle {symbol}\rangle = {mean:.3f}\ \pm\ {std:.3f}$" + title_range)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(float(xv[0]), float(xv[-1]) if xv.size > 1 else float(xv[0]) + 1)
        ax.set_ylim(*ylim)
        box_ticks(ax)
        if created:
            fig.tight_layout()
        return fig, ax
