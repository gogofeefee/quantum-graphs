#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ring (closed) — dispersive neff(k)
===================================

Same double-ring topology as config_nconst.py but with neff(k) and ng(k)
loaded from MPB simulation data.

Geometry
--------
One 4-port vertex, two self-loops:
    port 0 ↔ port 2  →  ring 1, circumference L1 = 2π R1
    port 1 ↔ port 3  →  ring 2, circumference L2 = 2π R2 (R2 = R1/√2)

Analysis pipeline:
    1. Dispersion plot
    2. Graph topology plot
    3. Spectrum computation
    4. Zeta-B plot
    5. Wavefunction for a few modes
    6. Entropy and IPR
    7. Spectral statistics: staircase, NNSD, Σ²/Δ₃
    8. Length spectrum

Each section is guarded by ``if True / False`` — flip to enable/disable.
See also: config_nconst.py
"""

# ============================================================================
#  Paths & imports
# ============================================================================

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

try:
    _here = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _argv0 = sys.argv[0] if sys.argv else ""
    _here  = (os.path.dirname(os.path.abspath(_argv0))
              if os.path.isfile(_argv0) else os.getcwd())



# Use the installed package (pip install -e .) or, failing that, this checkout.
try:
    import quantum_graphs  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(_here, "..", "..", "..")))

from quantum_graphs.closed_graphs import DirectionalGraphs
from quantum_graphs.dispersion import load_mpb_indices, plot_mpb_indices_vs_k, apply_index_scaling


# ============================================================================
#  Ring geometry
# ============================================================================

R1 = 100.0
R2 = R1 / np.sqrt(2)
L1 = 2.0 * np.pi * R1
L2 = 2.0 * np.pi * R2

print(f"Ring geometry: R1 = {R1:.2f} µm  →  L1 = {L1:.3f} µm")
print(f"               R2 = {R2:.4f} µm  →  L2 = {L2:.3f} µm")

vertex_positions = [(0.0, 0.0)]
# Bonds (i, p, j, q, L): port p of vertex i <-> port q of vertex j, length L (um).
# Ports (0, 1) are one arm of the coupler, ports (2, 3) the other arm.
bonds = [
    (0, 0, 0, 2, L1),
    (0, 1, 0, 3, L2),
]


# ============================================================================
#  MPB dispersion data
# ============================================================================

_mpb_dir = os.path.abspath(os.path.join(
    _here, "..", "..", "..", "data", "mpb", "shallow_etched_si_on_sio2_w0.40_h0.22_rib0.08"))
neff_npz = os.path.join(_mpb_dir, "neff_vs_kvac_band1_full.npz")
ng_npz   = os.path.join(_mpb_dir, "group_index_vs_kvac_band1_full.npz")

k_neff, neff_raw, neff_func, k_ng, ng_raw, ng_func = load_mpb_indices(neff_npz, ng_npz)


# ============================================================================
#  1. Dispersion plot
# ============================================================================

if True:
    plot_mpb_indices_vs_k(k_neff, neff_raw, neff_func,
                           k_ng,   ng_raw,   ng_func,
                           n_plot=10_000)
    plt.show()


# ============================================================================
#  Optical parameters
# ============================================================================

index_multiplier = 1.0
neff, ng = apply_index_scaling(neff_func, ng_func, scale=index_multiplier)
if index_multiplier != 1.0:
    print(f"✓ Index multiplier: ×{index_multiplier:.6f}")

wavelength_range = (1.48, 1.64)
C                = 0.5


# ============================================================================
#  Instantiate DirectionalGraphs
# ============================================================================

graph = DirectionalGraphs(
    vertex_positions = vertex_positions,
    bonds            = bonds,
    couplings = C,
    neff             = neff,
    ng               = ng,
    wavelength_range = wavelength_range,
    name = (
        f"DoubleRing_nfunc_R1={R1:.0f}_R2={R2:.2f}_C{C:.2f}"
        + (f"_nx{index_multiplier:.5f}" if index_multiplier != 1.0 else "")
    ),
    base_dir = _here,
)

print(f"\nGraph summary:")
print(f"  Vertices     : {graph.n_vertices}")
print(f"  Bonds        : {graph.n_bonds}")
print(f"  Total length : {graph.total_length:.3f} µm")
print(f"  Save path    : {graph.save_path}\n")


# ============================================================================
#  2. Topology plot
# ============================================================================

if True:
    fig, _ = graph.plot_graph(show_lengths=True)
    fig.savefig(graph.figure_path("graph_lengths.pdf"))
    fig, _ = graph.plot_graph(show_lengths=False)
    fig.savefig(graph.figure_path("graph.pdf"))
    plt.show()


# ============================================================================
#  3. Spectrum
# ============================================================================

if True:
    spectrum, degeneracies = graph.compute_spectrum(
        show_progress = True,
        save_spectrum = True,
        overwrite     = False,
    )
    print(f"\nSpectrum: {len(spectrum)} eigenvalues found.")


# ============================================================================
#  4. Zeta-B
# ============================================================================

if True:
    fig, _ = graph.plot_zeta_B(wavelength_range=None, N_plot=500_000, spectrum=None)
    fig.savefig(graph.figure_path("zeta_B.pdf"))
    xlim_zoom = (1.51, 1.53)
    fig, _ = graph.plot_zeta_B(wavelength_range=xlim_zoom, N_plot=100_000, spectrum=spectrum,
                               xlim=xlim_zoom)
    fig.savefig(graph.figure_path("zeta_B_zoom.pdf"))
    plt.show()


# ============================================================================
#  5. Wavefunction
# ============================================================================

if True:
    for mode_idx in [0, 5]:
        a_in = graph.compute_wavefunction(spectrum[mode_idx], tol=1e-4)
        fig, _ = graph.plot_wavefunction(a_in=a_in, k=spectrum[mode_idx])
        fig.savefig(graph.figure_path(f"wavefunction_mode{mode_idx}.pdf"))
    plt.show()


# ============================================================================
#  6. Entropy and IPR
# ============================================================================

if True:
    fig, _ = graph.plot_entropy(wavelength_range=None)
    fig.savefig(graph.figure_path("entropy.pdf"))
    fig, _ = graph.plot_ipr(wavelength_range=None)
    fig.savefig(graph.figure_path("ipr.pdf"))
    plt.show()


# ============================================================================
#  7. Spectral statistics
# ============================================================================

if True:
    wavelength_range_stats = None

    fig, _ = graph.plot_staircase_function(
        plot_weyl=True,
        wavelength_range=wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("staircase.pdf"))
    fig, _ = graph.plot_weyl_difference(wavelength_range=wavelength_range_stats)
    fig.savefig(graph.figure_path("weyl_difference.pdf"))
    fig, _ = graph.plot_nnsd(
        width=0.1, xlim=(0, 3),
        ensembles=["goe", "gue", "poissonian"],
        color_list=["r-", "g--", "b-."],
        wavelength_range=wavelength_range_stats,
        yscale="linear",
    )
    fig.savefig(graph.figure_path("nnsd.pdf"))
    fig, _ = graph.plot_nnsd(
        width=0.1, xlim=(0, 3),
        ensembles=["goe", "gue", "poissonian"],
        color_list=["r-", "g--", "b-."],
        wavelength_range=wavelength_range_stats,
        cumulative=True,
    )
    fig.savefig(graph.figure_path("nnsd_cumulative.pdf"))
    fig, _ = graph.plot_number_variance(
        L_max=10, L_step=0.1,
        ensembles=["goe", "gue", "poissonian"],
        color_list=["r-", "g--", "b-."],
        wavelength_range=wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("number_variance.pdf"))
    fig, _ = graph.plot_spectral_rigidity(
        L_max=10, L_step=0.1,
        ensembles=["goe", "gue", "poissonian"],
        color_list=["r-", "g--", "b-."],
        wavelength_range=wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("spectral_rigidity.pdf"))
    plt.show()


# ============================================================================
#  8. Length spectrum
# ============================================================================

if True:
    fig, _ = graph.plot_length_spectrum(
        L_max    = 3000,
        n_points = 100_000,
    )
    fig.savefig(graph.figure_path("length_spectrum.pdf"))
    plt.show()
