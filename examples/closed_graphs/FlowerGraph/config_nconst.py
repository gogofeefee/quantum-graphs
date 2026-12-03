#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FlowerGraph (closed) — constant neff, constant C = 0.5
======================================================

Geometry
--------
Five 4-port directional couplers (C = 0.5) placed on a pentagon. Each pair of
neighbouring vertices is joined by TWO bonds of different lengths (a short
inner arc and a long outer arc), so that the graph looks like a five-petal
flower:

    10 bonds, 20 directed bonds, total length L_tot = 1599.62 um.

The vertex positions and bond lengths below are those of a fabricated
silicon device (typical length 65 um, coupler length 3.5 um), written out
explicitly (device of H. Girin et al., "Graphs on chip: a silicon
photonics platform", arXiv:2605.12538, 2026); the vertex positions are
only used for drawing.

Multiple bonds between the same pair of vertices are ordinary bonds of the
list, drawn as arcs; ``bond_spacing`` only controls how far apart they are
drawn.

Analysis pipeline: same as the DoubleRing example (topology, spectrum,
secular function, wavefunctions, entropy / IPR, spectral statistics, length
spectrum). Spectral statistics are computed twice, on the full window and on
a sub-window, to show the ``wavelength_range`` option of the statistics.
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
except NameError:                      # e.g. run cell-by-cell in an IDE
    _here = os.getcwd()


# Use the installed package (pip install -e .) or, failing that, this checkout.
try:
    import quantum_graphs  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(_here, "..", "..", "..")))

from quantum_graphs.closed_graphs import DirectionalGraphs


# ============================================================================
#  Geometry
# ============================================================================

# (x, y) in um -- for drawing only
vertex_positions = [
    (  0.000,  73.539),   # vertex 0
    (-64.244,  20.874),   # vertex 1
    (-33.058, -45.500),   # vertex 2
    ( 35.379, -48.695),   # vertex 3
    ( 78.195,  25.407),   # vertex 4
]

# Bonds (i, p, j, q, L): port p of vertex i <-> port q of vertex j, length L (um).
# Ports (0, 1) are one arm of the coupler, ports (2, 3) the other arm.
bonds = [
    (0, 0, 4, 1, 123.830),   # petal 0-4
    (0, 2, 4, 3, 224.798),
    (0, 1, 1, 0, 112.068),   # petal 0-1
    (0, 3, 1, 2, 215.516),
    (1, 1, 2, 0, 100.260),   # petal 1-2
    (1, 3, 2, 2, 207.531),
    (2, 1, 3, 0, 92.901),   # petal 2-3
    (2, 3, 3, 2, 183.485),
    (3, 1, 4, 0, 116.961),   # petal 3-4
    (3, 3, 4, 2, 222.271),
]


# ============================================================================
#  Optical parameters
# ============================================================================

neff                   = 3.97           # constant index (here the group index of the waveguide)
wavelength_range       = (1.40, 1.70)   # vacuum wavelength window (um)
wavelength_range_sub   = (1.48, 1.55)   # sub-window used for a second set of statistics
C_all                  = 0.5            # same coupling for all 5 couplers

# Other possibilities, for later:
#   C_all = {0: 0.5, 1: 0.3, 2: 0.5, 3: 0.7, 4: 0.5}   # one coupling per vertex
#   C_all = lambda k: 0.5 + 0.1 * np.cos(3 * k)         # wavelength-dependent coupling
#   neff  = lambda k: 2.4 + 0.1 * (k - 4.0)             # dispersive index


# ============================================================================
#  Build the graph
# ============================================================================

graph = DirectionalGraphs(
    vertex_positions       = vertex_positions,
    bonds                  = bonds,
    couplings       = C_all,
    neff                   = neff,
    wavelength_range       = wavelength_range,
    bond_spacing           = [40, -40, -40, -40, -40],   # drawing only
    name                   = f"FlowerGraph_neff{neff:.3f}_C{C_all:.2f}",
    base_dir               = _here,
)

print("\nGraph summary:")
print(f"  Vertices                 : {graph.n_vertices}")
print(f"  Bonds                    : {graph.n_bonds}")
print(f"  Total length             : {graph.total_length:.3f} um")
print(f"  Save path                : {graph.save_path}\n")


# ============================================================================
#  1. Topology plot
# ============================================================================

if True:
    fig, _ = graph.plot_graph(show_lengths=True)
    fig.savefig(graph.figure_path("graph_lengths.pdf"))
    fig, _ = graph.plot_graph(show_lengths=True, show_port_markers=True)
    fig.savefig(graph.figure_path("graph_lengths_ports.pdf"))
    plt.show()


# ============================================================================
#  2. Spectrum
# ============================================================================

# ~1600 eigenvalues in this window, found in a few seconds; the result is
# cached and re-loaded instantly afterwards.
spectrum, degeneracies = graph.compute_spectrum(
    show_progress = True,
    save_spectrum = True,
    overwrite     = False,
)
print(f"\nSpectrum: {len(spectrum)} eigenvalues found.")
print(f"Degeneracies present: {sorted(set(np.asarray(degeneracies).tolist()))}")


# ============================================================================
#  3. Secular function, zoomed
# ============================================================================

if True:
    xlim_zoom = (1.51, 1.52)
    fig, _ = graph.plot_zeta_B(wavelength_range=xlim_zoom, N_plot=50_000,
                               spectrum=spectrum, xlim=xlim_zoom)
    fig.savefig(graph.figure_path("zeta_B_zoom.pdf"))
    plt.show()


# ============================================================================
#  4. Wavefunctions
# ============================================================================

if True:
    for mode_idx in [0, 100]:
        a_in = graph.compute_wavefunction(spectrum[mode_idx], tol=1e-4)
        fig, _ = graph.plot_wavefunction(a_in=a_in, k=spectrum[mode_idx])
        fig.savefig(graph.figure_path(f"wavefunction_mode{mode_idx}.pdf"))
    plt.show()


# ============================================================================
#  5. Entropy and IPR of every eigenmode
# ============================================================================

if True:
    fig, _ = graph.plot_entropy(wavelength_range=None)
    fig.savefig(graph.figure_path("entropy.pdf"))
    fig, _ = graph.plot_ipr(wavelength_range=None)
    fig.savefig(graph.figure_path("ipr.pdf"))
    plt.show()


# ============================================================================
#  6. Spectral statistics -- full window, then a sub-window
# ============================================================================
#  Every plotting method draws into the axes given by ``ax=``: here the six
#  statistics of one window are panels of a single figure.

if True:
    rmt = dict(ensembles=["goe", "gue", "poissonian"], color_list=["r-", "g--", "b-."])
    for tag, wr in (("full", None), ("sub", wavelength_range_sub)):
        print(f"\n--- statistics on the {tag} window ---")
        fig, axs = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
        graph.plot_staircase_function(plot_weyl=True, wavelength_range=wr, ax=axs[0, 0])
        graph.plot_weyl_difference(wavelength_range=wr, ax=axs[1, 0])
        graph.plot_nnsd(width=0.1, xlim=(0, 3), wavelength_range=wr, ax=axs[0, 1], **rmt)
        graph.plot_nnsd(xlim=(0, 3), cumulative=True, wavelength_range=wr, ax=axs[1, 1], **rmt)
        graph.plot_number_variance(L_max=10, L_step=0.1, wavelength_range=wr, ax=axs[0, 2], **rmt)
        graph.plot_spectral_rigidity(L_max=10, L_step=0.1, wavelength_range=wr, ax=axs[1, 2],
                                     **rmt)
        fig.suptitle(f"FlowerGraph, {tag} window")
        fig.savefig(graph.figure_path(f"statistics_{tag}.pdf"))
    plt.show()


# ============================================================================
#  7. Length spectrum
# ============================================================================

if True:
    fig, _ = graph.plot_length_spectrum(L_max=3000, n_points=100_000)
    fig.savefig(graph.figure_path("length_spectrum.pdf"))
    plt.show()

print("\nDone.")
