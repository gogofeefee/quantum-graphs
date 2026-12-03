"""
TopologyPlotMixin — ``plot_graph``, the topology figure shared by every graph
class (see :mod:`quantum_graphs.plotting.drawing`).
"""

import matplotlib.pyplot as plt
import numpy as np

from .drawing import draw_graph


class TopologyPlotMixin:
    """The topology figure ``plot_graph`` of every graph class."""

    def plot_graph(self, show_lengths=False, show_port_markers=False, show_labels=True,
                   show_leads=True, vertex_labels=None, length_format=None, size=1.0,
                   bond_linewidth=None, bond_color="black", ax=None, title=None, figsize=None):
        """
        Plot the graph: bonds (parallel bonds as arcs, self-loops as teardrops),
        vertices with their labels, and optionally the bond lengths, the port
        markers of 4-port vertices (blue: ports 0, 1; orange: ports 2, 3) and the
        leads (dashed, if ``lead_orientations`` is known).

        Every size comes from the drawing (vertex positions), not from the bond
        lengths, and text is drawn in data units: the figure keeps its
        proportions in a subplot or on a full page, vertex labels fit in their
        disks and length labels are moved along their bond to avoid each other.

        Parameters
        ----------
        vertex_labels : None, str, sequence, dict or callable
            None: 1, 2, ... ("A" for access couplers); a format string such as
            ``"v{}"`` (vertex index); one label per vertex; {vertex: label}; or
            a function vertex -> label.
        length_format : str or callable, optional
            Format of the length labels (default "{:.1f}", "{:.0f}" from 1000 µm).
        size : float
            Scale factor of the vertices, port markers, text and line width
            (1.5 for a figure that will be printed small).
        bond_linewidth : float, optional
            Line width in points (default: matched to the vertex disks).
        ax : matplotlib axes, optional
            Draw into this axes (e.g. one panel of a figure, or as a background).
        figsize : (float, float), optional
            Default: 8 inches on the longer side, the other from the drawing.

        Returns ``(fig, ax)``.
        """
        created = ax is None
        if created:
            if figsize is None:
                xmin, xmax, ymin, ymax = self.bond_paths.bounds()
                aspect = float(np.clip((ymax - ymin) / max(xmax - xmin, 1e-9), 0.4, 2.5))
                figsize = (8.0, 8.0 * aspect) if aspect <= 1 else (8.0 / aspect, 8.0)
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        draw_graph(ax, self.bond_paths, show_lengths=show_lengths,
                   show_port_markers=show_port_markers, show_labels=show_labels,
                   lead_orientations=getattr(self, "lead_orientations", None) if show_leads else None,
                   vertex_labels=vertex_labels, length_format=length_format, size=size,
                   bond_linewidth=bond_linewidth, bond_color=bond_color)
        if title:
            ax.set_title(title)
        if created:
            fig.tight_layout(pad=0.5)
        return fig, ax
