"""
SpectralPlotsMixin — staircase, NNSD, number variance, spectral rigidity and
length spectrum, shared by closed and open graphs.

Every method takes the selection of :mod:`quantum_graphs.core.spectral_stats`:
``sector`` (None = desymmetrised spectrum, an index, or "all"), an explicit
``spectrum`` (e.g. measured peaks ``graph.exp_spectrum``) and
``wavelength_range`` (µm) to restrict the levels to a sub-window. The default
random-matrix curves are Poisson and the ensemble expected for the selected
sectors (GOE with time-reversal symmetry, GUE otherwise).

Each method draws one panel into ``ax`` (new figure if None) and returns
``(fig, ax)``; the data come from ``unfolded_spectrum``, ``sigma2``,
``delta3``, ``length_spectrum``. Conventions: :mod:`quantum_graphs.plotting.style`.
"""

import numpy as np
from matplotlib.ticker import AutoMinorLocator

from ..core.config import log
from .statistics import plot_nnsd, plot_number_variance, plot_spectral_rigidity
from .style import box_ticks, new_axes, regular_major_locator


class SpectralPlotsMixin:
    """Figures of the spectral statistics (see the module docstring)."""

    # =========================================================================
    # Selection
    # =========================================================================

    def _plot_levels(self, spectrum, sector, wavelength_range, minimum, what):
        """Sorted real levels of the selection, with a one-line report."""
        k = self._stats_levels(spectrum, sector, wavelength_range)
        if k.size < minimum:
            raise ValueError(f"{what}: {k.size} level(s) after selection / filtering.")
        if spectrum is not None:
            source = "given spectrum"
        else:
            source = {None: "desymmetrised spectrum", "all": "all levels"}.get(
                sector, f"sector {sector}")
        log(f"[{what}] {k.size} levels ({source}), L_sel = {self.weyl_length(sector):.3f} µm, "
            f"expected ensemble {self.spectral_ensemble(sector)}.")
        return k

    def _default_ensembles(self, sector):
        ens = self.spectral_ensemble(sector)
        return ["poissonian", ens.lower()] if ens else ["poissonian", "goe", "gue"]

    # =========================================================================
    # Staircase
    # =========================================================================

    def plot_staircase_function(self, plot_weyl=True, spectrum=None, sector=None,
                                wavelength_range=None, ax=None):
        """
        Spectral staircase N(k) of the selected levels with the Weyl law
        N(k) = (L_sel/2π) ∫ n_g dk, and the wavelength on a top axis.

        Parameters
        ----------
        plot_weyl : bool
        spectrum, sector, wavelength_range
            Selection (see the module docstring).
        ax : Axes or None

        Returns
        -------
        fig, ax
        """
        k = self._plot_levels(spectrum, sector, wavelength_range, 1, "Staircase")
        n = k.size
        fig, ax, _ = new_axes(ax, scale=(1.0, 1.125), layout="constrained")
        ax.step(np.insert(k, 0, k[0]), np.arange(n + 1), where="post",
                label=r"$N(k)$", color="k", lw=2)
        if plot_weyl:
            k_grid = np.linspace(k[0], k[-1], 1000)
            ax.plot(k_grid, self.weyl_staircase(k_grid, sector, k0=k[0]) + 0.5, "r--", lw=1.5,
                    label=r"$N_{\mathrm{Weyl}}(k)$")

        def k_to_lam(k_val):
            with np.errstate(divide="ignore", invalid="ignore"):
                return 2 * np.pi / np.asarray(k_val, dtype=float)
        secax = ax.secondary_xaxis("top", functions=(k_to_lam, k_to_lam))
        secax.set_xlabel(r"Wavelength $\lambda$ (µm)", labelpad=14)
        secax.xaxis.set_major_locator(regular_major_locator())
        secax.xaxis.set_minor_locator(AutoMinorLocator(2))
        secax.tick_params(axis="x", which="both", top=True, bottom=False, direction="in",
                          labeltop=True)

        ax.set_title(fr"$L_{{\rm sel}} = {self.weyl_length(sector):.2f}\ \mu m$")
        ax.set_xlabel(r"$k$ (µm$^{-1}$)")
        ax.set_ylabel(r"$N(k)$")
        ax.set_xlim(k[0], k[-1])
        ax.set_ylim(0, n)
        box_ticks(ax)
        return fig, ax

    def plot_weyl_difference(self, x="index", spectrum=None, sector=None,
                             wavelength_range=None, ax=None):
        """
        Fluctuating part N_Weyl(k) − N(k) of the staircase, vs mode index
        (``x="index"``) or wavelength in nm (``x="wavelength"``).

        Returns
        -------
        fig, ax
        """
        if x not in ("index", "wavelength"):
            raise ValueError("x must be 'index' or 'wavelength'.")
        k = self._plot_levels(spectrum, sector, wavelength_range, 1, "Staircase")
        n = k.size
        delta = self.weyl_staircase(k, sector, k0=k[0]) + 0.5 - np.arange(1, n + 1)
        if x == "index":
            xv, xlabel, xlim = np.arange(n), "Mode index", (0, n - 1)
        else:
            xv, xlabel = 2 * np.pi / k * 1e3, r"Wavelength $\lambda$ (nm)"
            xlim = (2e3 * np.pi / k[-1], 2e3 * np.pi / k[0])
        fig, ax, created = new_axes(ax)
        ax.plot(xv, delta, "k-", lw=2)
        ax.axhline(0, color="gray", linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$N_{\mathrm{Weyl}}(k) - N(k)$")
        ax.set_xlim(*xlim)
        box_ticks(ax)
        if created:
            fig.tight_layout()
        return fig, ax

    # =========================================================================
    # Short-range correlations (NNSD)
    # =========================================================================

    def plot_nnsd(self, width=0.1, xlim=None, ensembles=None, cumulative=False,
                  color_list=None, spectrum=None, sector=None, wavelength_range=None,
                  yscale="linear", ax=None):
        """
        Nearest-neighbour spacing distribution of the unfolded selection
        (spacings: ``np.diff(graph.unfolded_spectrum(...))``), see
        :func:`quantum_graphs.plotting.plot_nnsd`.

        Parameters
        ----------
        width, xlim, cumulative, yscale, color_list
            As :func:`quantum_graphs.plotting.plot_nnsd`.
        ensembles : list or None
            Curves among 'poissonian', 'goe', 'gue', 'gse' (default: Poisson
            and the expected ensemble).
        spectrum, sector, wavelength_range
            Selection (see the module docstring).
        ax : Axes or None

        Returns
        -------
        fig, ax
        """
        ensembles = self._default_ensembles(sector) if ensembles is None else ensembles
        k = self._plot_levels(spectrum, sector, wavelength_range, 2, "NNSD")
        spacings = np.diff(self.unfolded_spectrum(k, sector))
        return plot_nnsd(spacings, ensembles=ensembles, width=width, xlim=xlim,
                         cumulative=cumulative, yscale=yscale, color_list=color_list, ax=ax)

    # =========================================================================
    # Long-range correlations (Σ² and Δ₃)
    # =========================================================================

    def plot_number_variance(self, L_max=10, L_step=0.2, ensembles=None, color_list=None,
                             spectrum=None, sector=None, wavelength_range=None, ax=None):
        """
        Number variance Σ²(L) of the unfolded selection (data: ``sigma2``) with
        the random-matrix curves (default: Poisson and the expected ensemble).

        Returns
        -------
        fig, ax
        """
        ensembles = self._default_ensembles(sector) if ensembles is None else ensembles
        k = self._plot_levels(spectrum, sector, wavelength_range, 2, "Sigma2")
        L, values = self.sigma2(L_max, L_step, spectrum=k, sector=sector)
        return plot_number_variance(L, values, ensembles=ensembles, L_max=L_max,
                                    color_list=color_list, ax=ax)

    def plot_spectral_rigidity(self, L_max=10, L_step=0.2, ensembles=None, color_list=None,
                               spectrum=None, sector=None, wavelength_range=None, ax=None):
        """
        Spectral rigidity Δ₃(L) of the unfolded selection (data: ``delta3``)
        with the random-matrix curves (default: Poisson and the expected ensemble).

        Returns
        -------
        fig, ax
        """
        ensembles = self._default_ensembles(sector) if ensembles is None else ensembles
        k = self._plot_levels(spectrum, sector, wavelength_range, 2, "Delta3")
        L, values = self.delta3(L_max, L_step, spectrum=k, sector=sector)
        return plot_spectral_rigidity(L, values, ensembles=ensembles, L_max=L_max,
                                      color_list=color_list, ax=ax)

    # =========================================================================
    # Length spectrum
    # =========================================================================

    def plot_length_spectrum(self, L_max=5000, n_points=100_000, spectrum=None, sector="all",
                             ignore_zero_peak=True, zero_window_um=None, ax=None):
        """
        Length spectrum ρ̂(ℓ) of ``length_spectrum`` (same ``L_max``,
        ``n_points``, ``spectrum``, ``sector``).

        Parameters
        ----------
        ignore_zero_peak : bool
            Exclude the ℓ ≈ 0 peak from the y-axis limit.
        zero_window_um : float or None
            Width of that exclusion (default max(100, 50 Δℓ)).
        ax : Axes or None

        Returns
        -------
        fig, ax
        """
        ell, rho_hat = self.length_spectrum(L_max, n_points, spectrum, sector)
        d_ell = float(ell[1] - ell[0]) if ell.size >= 2 else float(L_max)
        if ignore_zero_peak:
            if zero_window_um is None:
                zero_window_um = max(100.0, 50 * d_ell)
            mask = ell > float(zero_window_um)
            ymax = float(np.max(rho_hat[mask])) if np.any(mask) else float(np.max(rho_hat[1:]))
        else:
            ymax = float(rho_hat.max())
        if not np.isfinite(ymax) or ymax <= 0:
            ymax = 1.0

        fig, ax, created = new_axes(ax)
        ax.plot(ell, rho_hat, color="black", lw=1.5)
        ax.set_xlim(0.0, float(L_max))
        ax.set_ylim(0.0, 1.05 * ymax)
        ax.set_xlabel(r"Length $\ell$ ($\mu$m)")
        ax.set_ylabel(r"$|\hat{\rho}(\ell)|$")
        box_ticks(ax)
        if created:
            fig.tight_layout()
        return fig, ax
