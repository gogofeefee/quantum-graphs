"""Plotting contract: every method runs, returns (fig, ax) / (fig, axs), draws into a
given ax, and never shows, closes or saves a figure (small graphs)."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pytest

import quantum_graphs as qg
from quantum_graphs.plotting import (PAPER_RC, paper_style, plot_nnsd, plot_number_variance,
                                     plot_spectral_rigidity)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    """The package must never call plt.show() or plt.close()."""
    def forbidden(*args, **kwargs):
        raise AssertionError("the package called plt.show() / plt.close()")
    monkeypatch.setattr(plt, "show", forbidden)
    monkeypatch.setattr(plt, "close", forbidden)
    yield
    monkeypatch.undo()


def check_single(result):
    fig, ax = result
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    assert ax.figure is fig and fig.number in plt.get_fignums()
    return fig, ax


def check_into(method, *args, **kwargs):
    """Drawn into a caller's axes: that figure and axes come back, no new figure."""
    fig, (_, ax) = plt.subplots(1, 2)
    n = len(plt.get_fignums())
    assert method(*args, ax=ax, **kwargs) == (fig, ax)
    assert len(plt.get_fignums()) == n


def check_multi(result, n):
    fig, axs = result
    axs = list(np.ravel(np.asarray(axs, dtype=object)))
    assert len(axs) == n and all(a.figure is fig for a in axs)
    return fig, axs


def test_closed_plots(save):
    g = qg.ClosedDirectionalGraphs(**qg.layouts.flower_graph(), couplings=0.5, neff=3.97,
                                   wavelength_range=(1.50, 1.51), bond_spacing=[40, -40],
                                   **save)
    check_single(g.plot_graph(show_lengths=True, show_port_markers=True))
    spectrum, _ = g.compute_spectrum()
    check_multi(g.plot_zeta_B(wavelength_range=(1.50, 1.502), N_plot=2000, spectrum=spectrum), 3)
    _, axs = plt.subplots(3, 1)
    assert g.plot_zeta_B(N_plot=200, axs=axs)[1] is axs
    a = g.compute_wavefunction(spectrum[0])
    check_single(g.plot_wavefunction(a_in=a, k=spectrum[0]))
    check_into(g.plot_wavefunction, a_in=a, k=spectrum[0])
    for method in (g.plot_entropy, g.plot_ipr):
        check_single(method())
        check_single(method(x="index"))
        check_into(method)
    check_single(g.plot_staircase_function(plot_weyl=True))
    check_into(g.plot_staircase_function)
    check_single(g.plot_weyl_difference(x="index"))
    check_into(g.plot_weyl_difference, x="wavelength")
    _, ax = check_single(g.plot_nnsd(ensembles=["goe", "gue", "poissonian"]))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["GOE", "GUE", "Poisson"]
    check_into(g.plot_nnsd, cumulative=True)
    check_into(g.plot_number_variance, L_max=4, L_step=0.5)
    check_into(g.plot_spectral_rigidity, L_max=4, L_step=0.5)
    _, ax = check_single(g.plot_length_spectrum(L_max=3000, n_points=5000))
    ell, rho = g.length_spectrum(L_max=3000, n_points=5000)
    assert np.array_equal(ax.lines[0].get_xydata(), np.column_stack([ell, rho]))
    assert list(g.save_path.glob("*.pdf")) == []                      # nothing saved


def test_base_closed_graph_plot(save):
    g = qg.ClosedGraphs(**qg.layouts.tetrahedron(), vertex_matrices=qg.neumann_matrix(3),
                        neff=2.41, wavelength_range=(1.50, 1.51), **save)
    check_single(g.plot_graph(show_lengths=True))


def test_open_plots(save):
    g = qg.OpenDirectionalGraphs(**qg.layouts.bow_tie_graph(open=True), couplings=0.5,
                                 access_couplings=0.3, neff=3.97, wavelength_range=(1.550, 1.553),
                                 **save)
    check_single(g.plot_graph(show_lengths=True, show_port_markers=True))
    g.find_resonances(im_min=-1e-4, im_max=0.0)
    check_single(g.plot_resonances_sigma())
    check_into(g.plot_resonances_sigma, plot_heatmap=False)
    with pytest.raises(RuntimeError, match="find_experimental_resonances"):
        g.plot_experimental_resonances()
    g.find_experimental_resonances(n_points=20_000, k_imag=2e-7, amp_threshold=0)
    check_multi(g.plot_experimental_resonances(), 3)
    check_multi(g.plot_experimental_resonances(x="k", show_peaks=False), 3)
    kw = dict(lambda_min=1.550, lambda_max=1.553, n_points=3000, components=(1, 0), k_imag=2e-6)
    check_single(g.plot_S_amplitude(spectrum=g.best_spectrum, x_axis="frequency", **kw))
    check_into(g.plot_S_phase, **kw)
    check_multi(g.plot_S_amplitude_phase(spectrum=g.best_spectrum, **kw), 2)
    check_multi(g.plot_S_fourier(xlim_um=(0, 3000), **kw), 1)
    kw2 = dict(kw, components=[(1, 0), (0, 0)])
    check_multi(g.plot_S_fourier(**kw2), 2)
    _, axs = plt.subplots(1, 2)
    assert check_multi(g.plot_S_complex_plane(axs=axs, **kw2), 2)[1] == list(axs)
    with pytest.raises(ValueError, match="needs 2 axes"):
        g.plot_S_complex_plane(axs=axs[:1], **kw2)
    lam, S = g.S_on_grid(1.550, 1.553, 3000, k_imag=2e-6)
    assert S.shape == (3000, g.n_leads, g.n_leads) and lam.size == 3000
    check_single(g.plot_energy_distribution(k=float(np.real(g.spectrum[0])) + 2e-6j,
                                            injection_port=0))
    check_single(g.plot_resonance_wavefunction(index=0))
    check_into(g.plot_resonance_wavefunction, index=0)
    for method in (g.plot_entropy, g.plot_ipr, g.plot_staircase_function, g.plot_nnsd):
        check_single(method())
    check_single(g.plot_number_variance(L_max=3, L_step=0.5))
    check_single(g.plot_length_spectrum(L_max=3000, n_points=5000))
    assert list(g.save_path.glob("*.pdf")) == []


def test_classical_plots(save):
    from matplotlib.animation import FuncAnimation
    g = qg.DirectionalClassicalGraphs(**qg.layouts.bow_tie_graph(), couplings=0.5, **save)
    check_single(g.plot_graph(show_lengths=True, show_port_markers=True))
    rho0 = g.basis_state(index=0)
    check_single(g.plot_rho(rho0))
    check_single(g.plot_rho_after_steps(rho0=rho0, n_steps=3))
    check_into(g.plot_rho_after_steps, rho0=rho0, n_steps=3)
    anim = g.animate_rho(rho0=rho0, n_steps=2, fps=5, n_subframes_move=2, n_subframes_fade=1)
    assert isinstance(anim, FuncAnimation)
    anim.save(g.figure_path("anim.gif"), writer="pillow")
    assert g.figure_path("anim.gif").exists()


def test_orbit_plots(save):
    po = qg.PeriodicOrbits(**qg.layouts.bow_tie_graph(), ng=3.97, **save)
    check_single(po.plot_graph(show_lengths=True))
    irr = po.find_irreducible_orbits()
    check_single(po.plot_orbit(sorted(irr)[0]))
    check_into(po.plot_orbit, sorted(irr)[0])
    po.export_orbits_csv(which="irreducible")
    assert len(list(po.save_path.glob("*.csv"))) == 1


def test_statistics_plots_of_any_spectrum():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.exponential(size=400))                  # Poisson levels, unit spacing
    _, ax = check_single(plot_nnsd(np.diff(x), ensembles=["poissonian"]))
    assert ax.get_xlabel() == "Spacing $s$"
    check_into(plot_nnsd, np.diff(x), cumulative=True, yscale="log")
    L, s2 = qg.stats.number_variance(x, 0.5, 5)
    _, ax = check_single(plot_number_variance(L, s2, ensembles=["poissonian", "goe"]))
    assert np.allclose(ax.collections[0].get_offsets(), np.column_stack([L, s2]))
    L, d3 = qg.stats.spectral_rigidity(x, 0.5, 5)
    check_into(plot_spectral_rigidity, L, d3, ensembles=[])


def test_paper_style_sets_and_restores_rcparams():
    before = mpl.rcParams["axes.labelsize"]
    with paper_style({"figure.figsize": (4, 3)}):
        assert mpl.rcParams["axes.labelsize"] == PAPER_RC["axes.labelsize"]
        fig, _ = plot_nnsd(np.ones(5))
        assert tuple(fig.get_size_inches()) == (4, 3)
    assert mpl.rcParams["axes.labelsize"] == before
