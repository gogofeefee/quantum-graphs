"""
Shared plotting: figure style, drawing helpers, and the statistics plots of any
spectrum.

    from quantum_graphs.plotting import paper_style, plot_nnsd
    with paper_style():                       # large fonts of the paper figures
        fig, ax = plot_nnsd(np.diff(unfolded_levels), ensembles=["poissonian", "goe"])

Conventions of every plotting method: :mod:`quantum_graphs.plotting.style`.
"""

from .statistics import plot_nnsd, plot_number_variance, plot_spectral_rigidity
from .style import PAPER_RC, paper_style

__all__ = ["PAPER_RC", "paper_style", "plot_nnsd", "plot_number_variance",
           "plot_spectral_rigidity"]
