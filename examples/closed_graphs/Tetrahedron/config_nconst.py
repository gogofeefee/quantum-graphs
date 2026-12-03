#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tetrahedron (closed) — constant neff
=====================================

Geometry
--------
Complete graph K4 (tetrahedron): 4 vertices, every pair connected exactly
once, so each vertex has degree 3.

    vertex 0 -- vertex 1
    vertex 0 -- vertex 2
    vertex 0 -- vertex 3
    vertex 1 -- vertex 2
    vertex 1 -- vertex 3
    vertex 2 -- vertex 3

Each vertex is a 3-port junction. The DirectionalGraphs 4-port coupler
model (constant C) does not apply here (it requires valency 4 exactly), so
every vertex uses the symmetric Neumann/Kirchhoff scattering matrix

    S = 2/3 * J - I_3

(J = all-ones 3x3 matrix), which is the natural equal-power-splitting
("50/50"-style) analogue of a constant coupler for a 3-port vertex.

Bond lengths come from an earlier "Foam3" device geometry
(lA=60, lB=sqrt(2)*lA, lC=sqrt(3)*lA um, l_pad=2.5 um, Dx=0), giving

    0-1 : 60.000 um   (straight, length lA)
    0-2 : 84.853 um   (straight, length lB)
    0-3 : 103.923 um  (straight, length lC)
    1-2 : 202.050 um  (arc)
    1-3 : 227.993 um  (arc)
    2-3 : 261.801 um  (arc)

Analysis pipeline:
    1. Graph topology plot
    2. Spectrum computation
    3. Zeta-B plot
    4. Wavefunction for a few modes
    5. Entropy and IPR
    6. Spectral statistics: staircase, NNSD, Sigma^2/Delta_3
    7. Length spectrum

Each section is guarded by ``if True / False`` — flip to enable/disable.
See also: ../SingleRing/config_nconst.py, ../DoubleRing/config_nconst.py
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

from quantum_graphs.closed_graphs import ClosedGraphs


# ============================================================================
#  Tetrahedron (K4) geometry
# ============================================================================

lA = 60.0                  # um
lB = np.sqrt(2) * lA       # um
lC = np.sqrt(3) * lA       # um

# Vertex layout (for plotting only — bond lengths below are set explicitly
# and do not need to match Euclidean distances between these positions).
vertex_positions = [
    (0.0, 0.0),
    (0.0, lA),
    (-np.sqrt(3) / 2 * lB, -0.5 * lB),
    ( np.sqrt(3) / 2 * lC, -0.5 * lC),
]

# Bonds (i, p, j, q, L): port p of vertex i <-> port q of vertex j, length L (um).
# Ports (0, 1) are one arm of the coupler, ports (2, 3) the other arm.
bonds = [
    (0, 0, 1, 0, 60.000000),   # 0-1, straight, lA
    (0, 1, 2, 0, 84.852814),   # 0-2, straight, lB
    (0, 2, 3, 0, 103.923048),   # 0-3, straight, lC
    (1, 2, 2, 1, 202.050456),   # 1-2, arc
    (1, 1, 3, 2, 227.993154),   # 1-3, arc
    (2, 2, 3, 1, 261.801408),   # 2-3, arc
]

print(f"Tetrahedron geometry: total length = {sum(b[4] for b in bonds):.3f} um")


# ============================================================================
#  Optical parameters
# ============================================================================

neff             = 2.41
wavelength_range = (1.48, 1.64)   # um


# ============================================================================
#  Vertex scattering matrices — symmetric Neumann/Kirchhoff 3-port
# ============================================================================

# 3-port Neumann vertex: S = 2/d * J - I_d  with d=3  (equal power splitting)
J3 = np.ones((3, 3), dtype=complex)
I3 = np.eye(3, dtype=complex)
S_vertex = (2.0 / 3.0) * J3 - I3

vertex_matrices = {i: S_vertex for i in range(4)}


# ============================================================================
#  Instantiate ClosedGraphs
# ============================================================================

graph = ClosedGraphs(
    vertex_positions = vertex_positions,
    bonds            = bonds,
    vertex_matrices  = vertex_matrices,
    neff             = neff,
    wavelength_range = wavelength_range,
    name             = f"Tetrahedron_nconst_neff{neff:.3f}",
    base_dir         = _here,
)

print(f"\nGraph summary:")
print(f"  Vertices     : {graph.n_vertices}")
print(f"  Bonds        : {graph.n_bonds}")
print(f"  Total length : {graph.total_length:.3f} um")
print(f"  Save path    : {graph.save_path}\n")


# ============================================================================
#  1. Topology plot
# ============================================================================

if True:
    fig, _ = graph.plot_graph(show_lengths=True)
    fig.savefig(graph.figure_path("graph_lengths.pdf"))
    fig, _ = graph.plot_graph(show_lengths=False)
    fig.savefig(graph.figure_path("graph.pdf"))

    # Bold thesis version: no lengths, large vertex bubbles/numbers and
    # thick bonds, legible even when the figure is shrunk down in print.
    fig, _ = graph.plot_graph(
        show_lengths=False,
        size=1.9,
    )
    fig.savefig(graph.figure_path("graph_thesis_bold.pdf"))
    plt.show()


# ============================================================================
#  2. Spectrum computation
# ============================================================================

if True:
    spectrum, degeneracies = graph.compute_spectrum(
        show_progress = True,
        save_spectrum = True,
        overwrite     = False,
    )
    print(f"\nSpectrum: {len(spectrum)} eigenvalues found.")
    for idx, (k, d) in enumerate(zip(spectrum[:10], degeneracies[:10], strict=True)):
        print(f"  {idx:4d}  k = {k:.10f}  deg = {d}")


# ============================================================================
#  3. Zeta-B
# ============================================================================

if True:
    fig, _ = graph.plot_zeta_B(
        wavelength_range = None,
        N_plot   = 500_000,
        spectrum = None,
    )
    fig.savefig(graph.figure_path("zeta_B.pdf"))
    xlim_zoom = (1.51, 1.53)
    fig, _ = graph.plot_zeta_B(
        wavelength_range = xlim_zoom,
        N_plot   = 100_000,
        spectrum = spectrum,
        xlim = xlim_zoom,
    )
    fig.savefig(graph.figure_path("zeta_B_zoom.pdf"))
    plt.show()


# ============================================================================
#  4. Wavefunction
# ============================================================================

if True:
    for mode_idx in [0, 5]:
        a_in = graph.compute_wavefunction(spectrum[mode_idx], tol=1e-4)
        fig, _ = graph.plot_wavefunction(a_in=a_in, k=spectrum[mode_idx])
        fig.savefig(graph.figure_path(f"wavefunction_mode{mode_idx}.pdf"))
    plt.show()


# ============================================================================
#  5. Entropy and IPR
# ============================================================================

if True:
    fig, _ = graph.plot_entropy(wavelength_range=None)
    fig.savefig(graph.figure_path("entropy.pdf"))
    fig, _ = graph.plot_ipr(wavelength_range=None)
    fig.savefig(graph.figure_path("ipr.pdf"))
    plt.show()


# ============================================================================
#  6. Spectral statistics
# ============================================================================

if True:
    wavelength_range_stats = None

    fig, _ = graph.plot_staircase_function(
        plot_weyl              = True,
        wavelength_range        = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("staircase.pdf"))
    fig, _ = graph.plot_weyl_difference(wavelength_range=wavelength_range_stats)
    fig.savefig(graph.figure_path("weyl_difference.pdf"))
    fig, _ = graph.plot_nnsd(
        width                   = 0.1,
        xlim                    = (0, 3),
        ensembles               = ["goe", "gue", "poissonian"],
        color_list               = ["r-", "g--", "b-."],
        wavelength_range        = wavelength_range_stats,
        yscale                   = "linear",
    )
    fig.savefig(graph.figure_path("nnsd.pdf"))
    fig, _ = graph.plot_nnsd(
        width                   = 0.1,
        xlim                    = (0, 3),
        ensembles               = ["goe", "gue", "poissonian"],
        color_list               = ["r-", "g--", "b-."],
        wavelength_range        = wavelength_range_stats,
        cumulative              = True,
    )
    fig.savefig(graph.figure_path("nnsd_cumulative.pdf"))
    fig, _ = graph.plot_number_variance(
        L_max                    = 10,
        L_step                   = 0.1,
        ensembles                = ["goe", "gue", "poissonian"],
        color_list                = ["r-", "g--", "b-."],
        wavelength_range        = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("number_variance.pdf"))
    fig, _ = graph.plot_spectral_rigidity(
        L_max                    = 10,
        L_step                   = 0.1,
        ensembles                = ["goe", "gue", "poissonian"],
        color_list                = ["r-", "g--", "b-."],
        wavelength_range        = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("spectral_rigidity.pdf"))
    plt.show()


# ============================================================================
#  7. Length spectrum
# ============================================================================

if True:
    fig, _ = graph.plot_length_spectrum(
        L_max    = 3000,
        n_points = 100_000,
    )
    fig.savefig(graph.figure_path("length_spectrum.pdf"))
    plt.show()
