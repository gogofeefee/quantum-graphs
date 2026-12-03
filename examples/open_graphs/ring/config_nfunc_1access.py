#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ring — single access coupler, dispersive neff(k)
=================================================

Geometry
--------
1 physical 4-port vertex (single access coupler).
The ring is a self-loop of total length L_ring = 2πR.
neff(k) and ng(k) are loaded from MPB .npz files.

Lead orientations: (0,0)→-150°, (0,2)→-30°.

Analysis pipeline:
    1. Graph topology plot
    2. Dispersion plots: neff(k), ng(k)
    3. Loss estimation
    4. Complex resonance finding
    5. Experimental resonance finding
    6. S-matrix: amplitude, amplitude+phase, Fourier, complex plane
    7. Energy distribution
    8. Spectral statistics: staircase, NNSD, Σ²/Δ₃

See also: config_nconst_1access.py, config_nconst_2access.py,
          config_nfunc_2access.py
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

from quantum_graphs.open_graphs import DirectionalGraphs
from quantum_graphs.dispersion import load_mpb_indices, plot_mpb_indices_vs_k, apply_index_scaling


# ============================================================================
#  Ring geometry
# ============================================================================

R      = 100.0
L_ring = 2.0 * np.pi * R

vertex_positions = [(0.0, 0.0)]

# Bond (i, p, j, q, L): port p of vertex i <-> port q of vertex j, length L (um)
bonds = [(0, 1, 0, 3, L_ring)]

# External leads (vertex, port), numbered in this order in the S-matrix
leads = [(0, 0), (0, 2)]

lead_orientations = {
    (0, 0): -150.0,
    (0, 2):  -30.0,
}

print(f"Ring geometry: R = {R:.1f} µm, L = {L_ring:.3f} µm")


# ============================================================================
#  MPB dispersion data
# ============================================================================

_mpb_dir = os.path.abspath(os.path.join(
    _here, "..", "..", "..", "data", "mpb", "shallow_etched_si_on_sio2_w0.40_h0.22_rib0.08"))
neff_npz = os.path.join(_mpb_dir, "neff_vs_kvac_band1_full.npz")
ng_npz   = os.path.join(_mpb_dir, "group_index_vs_kvac_band1_full.npz")

k_neff, neff_raw, neff_func, k_ng, ng_raw, ng_func = load_mpb_indices(neff_npz, ng_npz)


# ============================================================================
#  1. Dispersion plots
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
    print(f"✓ Index multiplier applied: ×{index_multiplier:.6f}")

wavelength_range = (1.48, 1.64)
C_internal       = 0.5
C_external       = 0.3


# ============================================================================
#  Instantiate DirectionalGraphs
# ============================================================================

graph = DirectionalGraphs(
    vertex_positions  = vertex_positions,
    bonds             = bonds,
    leads             = leads,
    couplings = C_internal,
    access_couplings = C_external,
    neff              = neff,
    ng                = ng,
    wavelength_range  = wavelength_range,
    lead_orientations = lead_orientations,
    name = (
        f"Ring_1access_nfunc_R{R:.0f}_C{C_external:.2f}"
        + (f"_nx{index_multiplier:.5f}" if index_multiplier != 1.0 else "")
    ),
    base_dir = _here,
)

print(f"\nGraph summary:")
print(f"  Vertices  : {graph.n_vertices}")
print(f"  Bonds     : {graph.n_bonds}")
print(f"  Leads     : {graph.n_leads}")
print(f"  Total length: {graph.total_length:.3f} µm")
print(f"  Save path : {graph.save_path}\n")


# ============================================================================
#  2. Topology plot
# ============================================================================

if True:
    fig, _ = graph.plot_graph(
        show_lengths      = True,
        show_port_markers = False,
    )
    fig.savefig(graph.figure_path("graph_lengths.pdf"))
    fig, _ = graph.plot_graph(
        show_lengths      = False,
        show_port_markers = True,
    )
    fig.savefig(graph.figure_path("graph_ports.pdf"))
    plt.show()


# ============================================================================
#  3. Loss estimation
# ============================================================================

alpha_dB_per_cm   = 1.0
coupler_loss_frac = 0.05

lambda_min, lambda_max = wavelength_range
k_mid    = 0.5 * (2 * np.pi / lambda_max + 2 * np.pi / lambda_min)
neff_mid = float(neff_func(k_mid))

k_imag_abs = np.log(10) / (1e4 * 20 * neff_mid) * alpha_dB_per_cm
k_imag_cpl = (
    -graph.n_vertices
    * np.log(1 - coupler_loss_frac)
    / (2 * neff_mid * graph.total_length)
)
k_imag = k_imag_abs + k_imag_cpl

print("=== Loss Contributions ===")
print(f"  k_mid                          = {k_mid:.4f} µm⁻¹")
print(f"  neff(k_mid)                    = {neff_mid:.5f}")
print(f"  Material absorption  k_imag_abs = {k_imag_abs:.3e} µm⁻¹")
print(f"  Coupler loss         k_imag_cpl = {k_imag_cpl:.3e} µm⁻¹")
print(f"  Total                k_imag     = {k_imag:.3e} µm⁻¹\n")


# ============================================================================
#  4. Complex resonance finding
# ============================================================================

if True:
    spectrum, degeneracies = graph.find_resonances(
        im_min = -2e-4,     # the poles lie at Im k = ln(√(1−C)) / (n_g L), n_g the group index
        im_max =  0.0,
        seeds_per_spacing = 4,    # Newton seeds per mean spacing of the resonances
        tol         = 1e-14,
        maxiter     = 100,
        max_rounds  = 6,        # deflation rounds
        eps_accept  = 1e-4,
        nullity_tol = 1e-4,
        overwrite   = False,
        verbose = True,
    )
    fig, _ = graph.plot_resonances_sigma()
    fig.savefig(graph.figure_path("resonances_sigma.pdf"))

    print(f"\nAccepted resonances ({len(spectrum)} total):")
    for idx, (k, d) in enumerate(zip(spectrum, degeneracies, strict=True)):
        print(f"  {idx:4d}  Re(k) = {np.real(k):.10e}  "
              f"Im(k) = {np.imag(k):.10e}  deg = {d}")
    plt.show()


# ============================================================================
#  5. Experimental resonance finding
# ============================================================================

if True:
    graph.find_experimental_resonances(
        n_points      = 2_000_000,
        component     = (1, 0),
        k_imag        = 8e-8,
        prominence    = None,
        amp_threshold = 0,
        distance      = 5,
        manual_lambda_peaks  = [],
        exclude_lambda_peaks = [],
        exclude_tol_nm       = 2e-4,
        overwrite    = False,
        verbose      = True,
    )
    fig, _ = graph.plot_experimental_resonances()
    fig.savefig(graph.figure_path("experimental_resonances.pdf"))
    plt.show()


# ============================================================================
#  6a. S-matrix amplitude
# ============================================================================

if True:
    fig, _ = graph.plot_S_amplitude(
        lambda_min = wavelength_range[0],
        lambda_max = wavelength_range[1],
        n_points   = 2_000_000,
        components = (1, 0),
        spectrum   = None,
        k_imag     = k_imag,
        x_axis     = "frequency",
    )
    fig.savefig(graph.figure_path("S_amplitude.pdf"))
    fig, _ = graph.plot_S_amplitude(
        lambda_min = wavelength_range[0],
        lambda_max = wavelength_range[1],
        n_points   = 2_000_000,
        components = (1, 0),
        spectrum   = graph.best_spectrum,
        k_imag     = k_imag,
        x_axis     = "frequency",
        reuse_if_included = True,
    )
    fig.savefig(graph.figure_path("S_amplitude_resonances.pdf"))
    plt.show()


# ============================================================================
#  6b. S-matrix amplitude + phase
# ============================================================================

if True:
    fig, _ = graph.plot_S_amplitude_phase(
        lambda_min = wavelength_range[0],
        lambda_max = wavelength_range[1],
        n_points   = 2_000_000,
        components = (1, 0),
        spectrum   = graph.best_spectrum,
        k_imag     = k_imag,
        x_axis     = "frequency",
        reuse_if_included = True,
    )
    fig.savefig(graph.figure_path("S_amplitude_phase.pdf"))
    plt.show()


# ============================================================================
#  6c. Length analysis: Fourier TF and length spectrum
#  — plot_S_fourier : Fourier transform of |S(λ)|² vs optical path length
#  — plot_length_spectrum : periodic-orbit sum ρ̂(ℓ) = |Σ_j exp(-i k_j neff ℓ)|
# ============================================================================

if True:
    fig, _ = graph.plot_S_fourier(
        lambda_min = wavelength_range[0],
        lambda_max = wavelength_range[1],
        n_points   = 2_000_000,
        components = (1, 0),
        k_imag     = k_imag,
        xlim_um    = (0, 3000),
        reuse_if_included = True,
    )
    fig.savefig(graph.figure_path("S_fourier.pdf"))

    fig, _ = graph.plot_length_spectrum(
        L_max    = 3000,
        n_points = 100_000,
        # spectrum = graph.exp_spectrum,
    )
    fig.savefig(graph.figure_path("length_spectrum.pdf"))
    plt.show()


# ============================================================================
#  6d. S-matrix complex-plane trajectory
# ============================================================================

if True:
    fig, _ = graph.plot_S_complex_plane(
        lambda_min = wavelength_range[0],
        lambda_max = wavelength_range[1],
        n_points   = 2_000_000,
        components = (1, 0),
        spectrum   = graph.best_spectrum,
        k_imag     = k_imag,
    )
    fig.savefig(graph.figure_path("S_complex_plane.pdf"))
    plt.show()


# ============================================================================
#  7. Energy distribution
# ============================================================================

if True:
    test_k = float(np.real(graph.best_spectrum[0])) + 1j * k_imag

    fig, _ = graph.plot_energy_distribution(
        k              = test_k,
        injection_port = 0,
        show_leads     = True,
    )
    fig.savefig(graph.figure_path("energy_distribution.pdf"))
    plt.show()


# ============================================================================
#  8. Spectral statistics
# ============================================================================

if True:
    use_experimental       = True
    wavelength_range_stats = None

    fig, _ = graph.plot_staircase_function(
        plot_weyl              = True,
        spectrum               = graph.exp_spectrum if use_experimental else None,
        wavelength_range       = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("staircase.pdf"))
    fig, _ = graph.plot_weyl_difference(
        spectrum=graph.exp_spectrum if use_experimental else None,
        wavelength_range=wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("weyl_difference.pdf"))

    fig, _ = graph.plot_nnsd(
        width                  = 0.1,
        xlim                   = (0, 3),
        ensembles              = ["goe", "gue", "poissonian"],
        color_list             = ["r-", "g--", "b-."],
        spectrum               = graph.exp_spectrum if use_experimental else None,
        wavelength_range       = wavelength_range_stats,
        yscale                 = "linear",
    )
    fig.savefig(graph.figure_path("nnsd.pdf"))
    fig, _ = graph.plot_nnsd(
        width                  = 0.1,
        xlim                   = (0, 3),
        ensembles              = ["goe", "gue", "poissonian"],
        color_list             = ["r-", "g--", "b-."],
        spectrum               = graph.exp_spectrum if use_experimental else None,
        wavelength_range       = wavelength_range_stats,
        cumulative             = True,
    )
    fig.savefig(graph.figure_path("nnsd_cumulative.pdf"))

    fig, _ = graph.plot_number_variance(
        L_max                  = 10,
        L_step                 = 0.1,
        ensembles              = ["goe", "gue", "poissonian"],
        color_list             = ["r-", "g--", "b-."],
        spectrum               = graph.exp_spectrum if use_experimental else None,
        wavelength_range       = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("number_variance.pdf"))
    fig, _ = graph.plot_spectral_rigidity(
        L_max                  = 10,
        L_step                 = 0.1,
        ensembles              = ["goe", "gue", "poissonian"],
        color_list             = ["r-", "g--", "b-."],
        spectrum               = graph.exp_spectrum if use_experimental else None,
        wavelength_range       = wavelength_range_stats,
    )
    fig.savefig(graph.figure_path("spectral_rigidity.pdf"))
    plt.show()
