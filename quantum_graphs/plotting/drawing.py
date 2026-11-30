"""
Drawing of a graph: bond paths and the elements shared by every figure.

:class:`BondPaths` gives each bond a curve in the plane, from its start vertex
(``i`` of ``(i, p, j, q, L)``) to its end vertex:

* a single bond between two vertices: a straight segment;
* parallel bonds between the same two vertices: quadratic Bézier arcs bowed
  symmetrically on both sides of the segment (an odd number keeps one straight);
* a self-loop: a teardrop (cubic Bézier) whose drawn length equals the bond
  length, pointing away from the other bonds of the vertex (all the loops of a
  graph are scaled down together if they would reach further than ~0.8 x the
  distance to the nearest other vertex).

Curves are parametrised by their arc-length fraction ``s`` in [0, 1], so a
quantity known along the bond (wavefunction, classical density) is drawn at
the right place even on a curved bond. The geometry is for drawing only; the
physics uses the bond lengths.

The functions ``draw_*`` add the usual elements to a matplotlib axes, in data
units (µm). Every size comes from the drawing itself, never from the bond
lengths: :func:`vertex_radius` (a fraction of the drawing size, smaller than
the distance between neighbouring vertices) sets the vertex disks, the port
markers and the text height. Text is drawn as paths in data units, so a figure
keeps its proportions at any figure size (a subplot or a full page) and vertex
labels always fit in their disk. :func:`draw_graph` combines the elements.
"""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

PORT_COLORS = ("#1f77b4", "#1f77b4", "#ff7f0e", "#ff7f0e")   # coupler ports (0, 1) | (2, 3)
_N_CURVE = 400


def _bezier(points, t):
    """Bézier curve of control ``points`` (shape (m, 2)) at parameters ``t``."""
    pts = np.asarray(points, dtype=float)
    m = len(pts) - 1
    t = np.asarray(t, dtype=float)[:, None]
    from math import comb
    return sum(comb(m, r) * (1 - t) ** (m - r) * t ** r * pts[r] for r in range(m + 1))


def _rotate(u, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])


class BondPaths:
    """Drawing curve of every bond of a :class:`~quantum_graphs.core.topology.Topology`.

    Parameters
    ----------
    topology : Topology
    bond_spacing : float, sequence or None
        Distance (µm) between neighbouring parallel arcs at their middle. A
        sequence is used cyclically, one value per group of parallel bonds;
        None means 0.3 × the distance between the two vertices.
    lead_orientations : dict or None
        {(v, p): angle in degrees} of the drawn leads; loops avoid them.
    loop_angle : float
        Half opening angle (degrees) of a teardrop.
    """

    def __init__(self, topology, bond_spacing=None, lead_orientations=None, loop_angle=35.0):
        self.topology = topology
        t = topology
        pos = t.positions
        controls = [None] * t.n_bonds
        spacing_seq = (None if bond_spacing is None or np.isscalar(bond_spacing)
                       else [float(x) for x in bond_spacing])
        n_group = 0
        for (i, j), group in t.parallel_groups().items():
            if i == j:
                continue
            d = pos[j] - pos[i]
            dist = float(np.hypot(*d))
            u = d / dist if dist > 0 else np.array([1.0, 0.0])
            normal = np.array([-u[1], u[0]])
            if len(group) > 1 and spacing_seq:
                spacing = spacing_seq[n_group % len(spacing_seq)]
                n_group += 1
            elif bond_spacing is not None and np.isscalar(bond_spacing):
                spacing = float(bond_spacing)
            else:
                spacing = 0.3 * dist if dist > 0 else 1.0
            for k, b in enumerate(group):
                offset = (k - (len(group) - 1) / 2.0) * spacing
                if (i, j) != (t.bonds[b][0], t.bonds[b][2]):
                    offset = -offset                   # same side whatever the bond orientation
                a, z = pos[t.bonds[b][0]], pos[t.bonds[b][2]]
                if offset == 0.0:
                    controls[b] = np.array([a, z])
                else:
                    controls[b] = np.array([a, 0.5 * (a + z) + 2.0 * offset * normal, z])

        lead_dirs = {}
        for (v, p), angle in (lead_orientations or {}).items():
            lead_dirs.setdefault(v, []).append(np.deg2rad(angle))
        theta = np.deg2rad(loop_angle)
        unit = _bezier([[0, 0], _rotate([1, 0], theta), _rotate([1, 0], -theta), [0, 0]],
                       np.linspace(0, 1, _N_CURVE))
        unit_length = float(np.sum(np.hypot(*np.diff(unit, axis=0).T)))
        # loops drawn with their length, all scaled down together if the largest would reach
        # further than 0.8 x the distance to the nearest other vertex
        tip = float(np.max(np.hypot(*unit.T)))
        loop_lengths = [t.length[b] for b in range(t.n_bonds) if t.bonds[b][0] == t.bonds[b][2]]
        d_nn = nearest_vertex_distance(pos)
        loop_scale = 1.0
        if loop_lengths and d_nn is not None:
            loop_scale = min(1.0, 0.8 * d_nn / (max(loop_lengths) / unit_length * tip))
        for v in range(t.n_vertices):
            loops = [b for b in t.vertex_bonds(v) if t.bonds[b][0] == t.bonds[b][2]]
            if not loops:
                continue
            c = pos[v]
            away = np.zeros(2)
            for b in t.vertex_bonds(v):
                i, _, j, _, _ = t.bonds[b]
                if i != j:
                    d = pos[j if i == v else i] - c
                    away -= d / max(np.hypot(*d), 1e-12)
            for a in lead_dirs.get(v, []):
                away -= np.array([np.cos(a), np.sin(a)])
            base = np.arctan2(away[1], away[0]) if np.hypot(*away) > 1e-9 else np.pi / 2
            busy = np.hypot(*away) > 1e-9
            spread = (min(np.deg2rad(70.0), np.pi / len(loops)) if busy
                      else 2 * np.pi / len(loops))
            for k, b in enumerate(loops):
                ang = base + (k - (len(loops) - 1) / 2.0) * spread
                u = np.array([np.cos(ang), np.sin(ang)])
                h = loop_scale * t.length[b] / unit_length
                controls[b] = np.array([c, c + h * _rotate(u, theta), c + h * _rotate(u, -theta), c])

        self._curves = []
        self._cum = []
        self._drawn = []
        for ctrl in controls:
            pts = _bezier(ctrl, np.linspace(0, 1, 2 if len(ctrl) == 2 else _N_CURVE))
            seg = np.hypot(*np.diff(pts, axis=0).T)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            self._curves.append(pts)
            self._cum.append(cum / cum[-1])
            self._drawn.append(float(cum[-1]))

    # -- geometry ---------------------------------------------------------------

    def curve(self, b):
        """Points of bond ``b`` from its start vertex to its end vertex, shape (n, 2)."""
        return self._curves[b]

    def point(self, b, s):
        """Points at arc-length fractions ``s`` (array) of bond ``b``, from its start."""
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        pts, cum = self._curves[b], self._cum[b]
        return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], axis=-1)

    def tangent(self, b, s):
        """Unit tangents (direction start -> end) at arc-length fractions ``s``."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        eps = 1e-3
        d = self.point(b, np.minimum(s + eps, 1.0)) - self.point(b, np.maximum(s - eps, 0.0))
        return d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-300)[:, None]

    def drawn_length(self, b):
        """Length of the drawn curve of bond ``b`` (µm in the figure; equal to the
        bond length for a self-loop, unless the loops were scaled down)."""
        return self._drawn[b]

    def directed_point(self, d, s):
        """Points at fractions ``s`` along directed bond ``d`` (from its source vertex)."""
        t = self.topology
        s = np.asarray(s, dtype=float)
        return self.point(t.bond_of(d), s if t.is_forward(d) else 1.0 - s)

    def directed_tangent(self, d, s):
        """Unit tangents along directed bond ``d`` (direction of propagation)."""
        t = self.topology
        s = np.asarray(s, dtype=float)
        b = t.bond_of(d)
        return self.tangent(b, s) if t.is_forward(d) else -self.tangent(b, 1.0 - s)

    def bounds(self):
        """(xmin, xmax, ymin, ymax) of all curves and vertices."""
        pts = np.vstack(self._curves + [self.topology.positions])
        return pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()


# ---------------------------------------------------------------------------
# Sizes, all taken from the drawing (never from the bond lengths)
# ---------------------------------------------------------------------------

def nearest_vertex_distance(positions, statistic="min"):
    """Distance from each vertex to its nearest other vertex (distinct positions only),
    reduced by ``statistic`` ("min" or "median"); None if fewer than two positions."""
    P = np.unique(np.asarray(positions, dtype=float).reshape(-1, 2), axis=0)
    if len(P) < 2:
        return None
    d = np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(np.median(nn) if statistic == "median" else nn.min())


def drawing_extent(paths):
    """Size of the drawing (µm): the larger side of the box holding every curve and vertex."""
    xmin, xmax, ymin, ymax = paths.bounds()
    return max(xmax - xmin, ymax - ymin, 1e-9)


def drawing_scale(paths):
    """Shortest drawn bond (µm, self-loops excluded when there are other bonds): reference
    length for elements placed along a bond (arrows, offsets)."""
    t = paths.topology
    drawn = [paths.drawn_length(b) for b in range(t.n_bonds) if t.bonds[b][0] != t.bonds[b][2]]
    if not drawn:
        drawn = [paths.drawn_length(b) for b in range(t.n_bonds)]
    return float(min(drawn)) if drawn else drawing_extent(paths)


def vertex_radius(paths, size=1.0):
    """Radius (µm) of the vertex disks: 4.5 % of the drawing size, at most 0.2 x the
    median distance from a vertex to its nearest neighbour and 0.35 x the smallest one
    (two disks never touch); ``size`` scales it (and, through it, port markers and text)."""
    r = 0.045 * drawing_extent(paths)
    d_min = nearest_vertex_distance(paths.topology.positions)
    d_med = nearest_vertex_distance(paths.topology.positions, "median")
    if d_min is not None and d_med is not None:
        r = min(r, 0.2 * d_med, 0.35 * d_min)
    return float(size) * r


def default_lead_length(paths):
    """Drawn length of a lead (µm): 0.3 x the median drawn bond, between 4 vertex radii
    and 0.3 x the drawing size."""
    t = paths.topology
    drawn = [paths.drawn_length(b) for b in range(t.n_bonds)]
    med = float(np.median(drawn)) if drawn else 0.0
    ext = drawing_extent(paths)
    return float(np.clip(0.3 * med, min(4.0 * vertex_radius(paths), 0.3 * ext), 0.3 * ext))


def points_per_unit(ax):
    """Typographic points per data unit of ``ax`` (equal aspect, current limits)."""
    ax.apply_aspect()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    return bbox.width / max(abs(x1 - x0), 1e-300) * 72.0 / ax.figure.dpi


def auto_linewidth(ax, radius, size=1.0):
    """Bond line width (points) matched to the vertex disks as they appear in ``ax``:
    0.14 x the disk radius, between 0.6 and 3.5 points (times ``size``)."""
    return float(np.clip(0.14 * radius * points_per_unit(ax), 0.6 * size, 3.5 * size))


# ---------------------------------------------------------------------------
# Text drawn as paths in data units
# ---------------------------------------------------------------------------

_BOLD = FontProperties(weight="bold")
_REGULAR = FontProperties()


def _digit_height(prop):
    return TextPath((0, 0), "0", size=1.0, prop=prop).get_extents().height


def text_extent(text, height, prop=_REGULAR):
    """(width, height) in data units of ``text`` drawn with digit height ``height``."""
    ext = TextPath((0, 0), str(text), size=1.0, prop=prop).get_extents()
    k = height / _digit_height(prop)
    return ext.width * k, ext.height * k


def draw_text(ax, xy, text, height, rotation=0.0, prop=_REGULAR, color="black",
              background=None, pad=0.3, zorder=8):
    """``text`` centred on ``xy``, as a filled path whose digits are ``height`` high
    (data units), rotated by ``rotation`` degrees; ``background`` (a colour) adds a
    box ``pad`` x height around it. Returns the box corners (4, 2)."""
    tp = TextPath((0, 0), str(text), size=1.0, prop=prop)
    ext = tp.get_extents()
    k = height / _digit_height(prop)
    tr = (Affine2D().translate(-0.5 * (ext.x0 + ext.x1), -0.5 * (ext.y0 + ext.y1))
          .scale(k).rotate_deg(rotation).translate(*xy))
    hw, hh = 0.5 * ext.width * k + pad * height, 0.5 * ext.height * k + pad * height
    box = (Affine2D().rotate_deg(rotation).translate(*xy)
           .transform(np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])))
    if background is not None:
        ax.add_patch(Polygon(box, closed=True, facecolor=background, edgecolor="none", alpha=0.9,
                             zorder=zorder - 0.5))
    ax.add_patch(PathPatch(tr.transform_path(tp), facecolor=color, edgecolor="none", lw=0,
                           zorder=zorder))
    return box


def label_angle(direction):
    """Text rotation (degrees) following ``direction``, never upside down."""
    ang = np.degrees(np.arctan2(direction[1], direction[0]))
    return ((ang + 90.0) % 180.0) - 90.0


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

def draw_bonds(ax, paths, bonds=None, color="black", linewidth=3.0, values=None, cmap=None,
               vmin=None, vmax=None, zorder=1, **kwargs):
    """Draw bond curves. ``values`` (one per drawn bond) colours them with ``cmap``;
    ``linewidth`` may be one value per drawn bond. Returns the LineCollection."""
    bonds = range(paths.topology.n_bonds) if bonds is None else list(bonds)
    lc = LineCollection([paths.curve(b) for b in bonds], linewidths=linewidth,
                        capstyle="round", joinstyle="round", zorder=zorder, **kwargs)
    if values is not None:
        lc.set_array(np.asarray(values, dtype=float))
        lc.set_cmap(cmap)
        lc.set_clim(vmin, vmax)
    else:
        lc.set_color(color)
    ax.add_collection(lc)
    return lc


def resolve_vertex_labels(topology, labels=None):
    """One label per vertex. ``labels``: None (``topology.vertex_labels``: 1, 2, ...,
    "A" for access couplers), a format string with one field for the vertex index
    (e.g. ``"v{}"`` -> v0, v1, ...), a sequence (one per vertex), a dict {vertex:
    label} (the others keep the default) or a function vertex -> label."""
    default = [str(topology.vertex_labels[v]) for v in range(topology.n_vertices)]
    if labels is None:
        return default
    if isinstance(labels, str):
        return [labels.format(v) for v in range(topology.n_vertices)]
    if callable(labels):
        return [str(labels(v)) for v in range(topology.n_vertices)]
    if isinstance(labels, dict):
        return [str(labels.get(v, default[v])) for v in range(topology.n_vertices)]
    labels = [str(x) for x in labels]
    if len(labels) != topology.n_vertices:
        raise ValueError(f"vertex_labels has {len(labels)} entries for {topology.n_vertices} vertices.")
    return labels


def draw_vertices(ax, topology, radius, labels=None, color="black", text_color="white",
                  vertices=None, zorder=5):
    """Vertex disks of radius ``radius`` (µm) with their labels (see
    :func:`resolve_vertex_labels`; ``labels=False`` for none). Every label fits in
    its disk; they share one text height (the median of the heights that fit, at
    most 0.95 x the radius), and only a label longer than the others is smaller."""
    vs = range(topology.n_vertices) if vertices is None else list(vertices)
    names = None if labels is False else resolve_vertex_labels(topology, labels)
    fit = {}
    if names:
        for v in vs:
            w, h = text_extent(names[v], 1.0, _BOLD)
            if w > 0:                                       # height for which the label fits in its disk
                fit[v] = min(0.95 * radius, 0.85 * radius / np.hypot(0.5 * w, 0.5 * h))
    common = float(np.median(list(fit.values()))) if fit else 0.0
    for v in vs:
        x, y = topology.positions[v]
        ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor=color, zorder=zorder))
        if names and v in fit:
            draw_text(ax, (x, y), names[v], min(common, fit[v]), prop=_BOLD, color=text_color,
                      zorder=zorder + 1)


def default_length_format(topology):
    """"{:.0f}" when a bond is 1000 µm or longer, else "{:.1f}"."""
    return "{:.0f}" if np.max(topology.length, initial=0.0) >= 1000.0 else "{:.1f}"


def _point_segment_distance(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-300), 0.0, 1.0)
    return np.hypot(*(P - (a + t[:, None] * ab)).T)


def _segment_distance(a, b, c, d):
    """Distance between segments [a, b] and [c, d]."""
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    if orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0:
        return 0.0
    return float(min(_point_segment_distance(np.array([c, d]), a, b).min(),
                     _point_segment_distance(np.array([a, b]), c, d).min()))


_LABEL_S = (0.5, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73, 0.21, 0.79)


def place_length_labels(paths, texts, height, avoid_radius=0.0):
    """Where to write one label per bond: ``{b: (xy, rotation, height)}``.

    Each label lies on its bond, along it, at the arc-length fraction (0.5 first,
    then further out) that least overlaps the other labels, the vertex disks
    (``avoid_radius``) and the other bonds; a label longer than its bond is
    shrunk (down to 0.55 x ``height``). Labels are modelled as capsules, two passes.
    """
    t = paths.topology
    nb = t.n_bonds
    drawn = np.array([paths.drawn_length(b) for b in range(nb)])
    samples = [paths.point(b, np.linspace(0.0, 1.0, int(np.clip(drawn[b] / (0.4 * height), 2, 3000))))
               for b in range(nb)]
    lo = np.array([p.min(axis=0) for p in samples])
    hi = np.array([p.max(axis=0) for p in samples])
    pos = np.asarray(t.positions, dtype=float)
    widths = [text_extent(txt, height)[0] for txt in texts]
    placed, where = {}, {}
    for _ in range(2):
        for b in np.argsort(drawn, kind="stable"):
            free = max(drawn[b] - 2.0 * avoid_radius, 0.0)
            f = float(np.clip(0.8 * free / (widths[b] + height), 0.55, 1.0))
            h, w = f * height, f * widths[b]
            r = 0.65 * h                                    # capsule radius (text + white margin)
            best = None
            for s in _LABEL_S:
                c = paths.point(b, s)
                u = paths.tangent(b, s)[0]
                half = max(0.5 * w - 0.5 * h, 0.0) * u
                a, e = c - half, c + half
                pen = 0.05 * h * abs(s - 0.5)
                for b2, (a2, e2, r2) in placed.items():
                    if b2 != b:
                        pen += 3.0 * max(0.0, r + r2 - _segment_distance(a, e, a2, e2))
                dv = _point_segment_distance(pos, a, e)
                pen += 2.0 * np.sum(np.maximum(0.0, avoid_radius + r - dv))
                near = np.flatnonzero(np.all(lo <= np.maximum(a, e) + r, axis=1)
                                      & np.all(hi >= np.minimum(a, e) - r, axis=1))
                for b2 in near:
                    if b2 != b:
                        pen += max(0.0, r - float(_point_segment_distance(samples[b2], a, e).min()))
                if best is None or pen < best[0] - 1e-12:
                    best = (pen, s, a, e, c, u, h, r)
            assert best is not None
            _, s, a, e, c, u, h, r = best
            placed[b] = (a, e, r)
            where[b] = (c, label_angle(u), h)
    return where


def draw_lengths(ax, paths, height, fmt=None, avoid_radius=0.0, zorder=8):
    """Write each bond length on its curve (see :func:`place_length_labels`), with
    digits ``height`` high (µm) on a white box. ``fmt``: format string or function
    of the length (default :func:`default_length_format`). Returns the label boxes."""
    t = paths.topology
    fmt = default_length_format(t) if fmt is None else fmt
    texts = [fmt(L) if callable(fmt) else fmt.format(L) for L in (b[4] for b in t.bonds)]
    where = place_length_labels(paths, texts, height, avoid_radius)
    return [draw_text(ax, where[b][0], texts[b], where[b][2], rotation=where[b][1],
                      background="white", pad=0.18, zorder=zorder) for b in range(t.n_bonds)]


def draw_port_markers(ax, paths, vertex_radius, marker_radius, colors=PORT_COLORS,
                      lead_orientations=None, linewidth=0.8, zorder=10):
    """Coloured disks at both ends of every bond and on the drawn leads, tangent
    to the vertex disk, on 4-port vertices (blue: ports 0, 1; orange: ports 2, 3)."""
    t = paths.topology
    for v, port in t.leads:
        u = lead_direction(lead_orientations, (v, port))
        if u is not None and t.valency[v] == len(colors):
            center = t.positions[v] + (vertex_radius + marker_radius) * u
            ax.add_patch(Circle(center, marker_radius, facecolor=colors[port],
                                edgecolor="black", linewidth=linewidth, zorder=zorder))
    for b, (i, p, j, q, L) in enumerate(t.bonds):
        for v, port, s, sign in ((i, p, 0.0, 1.0), (j, q, 1.0, -1.0)):
            if t.valency[v] != len(colors):
                continue
            # point of the curve at distance vertex_radius + marker_radius from the vertex
            target = vertex_radius + marker_radius
            ss = np.linspace(0, 1, 2000)
            pts = paths.point(b, ss if s == 0.0 else 1.0 - ss)
            dist = np.hypot(*(pts - t.positions[v]).T)
            idx = np.argmax(dist >= target) if np.any(dist >= target) else len(ss) - 1
            ax.add_patch(Circle(pts[idx], marker_radius, facecolor=colors[port],
                                edgecolor="black", linewidth=linewidth, zorder=zorder))


def lead_direction(lead_orientations, lead):
    """Unit vector of a drawn lead (None if it has no orientation)."""
    if not lead_orientations or tuple(lead) not in lead_orientations:
        return None
    a = np.deg2rad(lead_orientations[tuple(lead)])
    return np.array([np.cos(a), np.sin(a)])


def draw_leads(ax, topology, lead_orientations, length, linewidth=2.0, zorder=1):
    """Dashed segments of length ``length`` (µm) for the leads that have an orientation;
    returns their end points."""
    ends = []
    for lead in topology.leads:
        u = lead_direction(lead_orientations, lead)
        if u is None:
            continue
        start = topology.positions[lead[0]]
        end = start + length * u
        ax.plot([start[0], end[0]], [start[1], end[1]], linestyle="--", linewidth=linewidth,
                color="black", zorder=zorder)
        ends.append(end)
    return ends


def intensity_cmap(cmap=None):
    """Colormap of the bond-intensity figures (default: Reds truncated at 0.75)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    if cmap is None:
        base = plt.get_cmap("Reds")
        return LinearSegmentedColormap.from_list(
            "Reds_truncated", [base(x) for x in np.linspace(0.0, 0.75, 256)])
    return plt.get_cmap(cmap) if isinstance(cmap, str) else cmap


def draw_bond_values(ax, paths, values, cmap=None, width_min=6.0, width_gain=8.0, zorder=1):
    """Bonds coloured and thickened by ``values`` in [0, 1] (one per bond), with a
    black outline. Returns the coloured LineCollection (for a colorbar)."""
    values = np.asarray(values, dtype=float)
    widths = width_min + width_gain * values
    draw_bonds(ax, paths, linewidth=widths + 2.0, color="black", zorder=zorder)
    return draw_bonds(ax, paths, linewidth=widths, values=values, cmap=intensity_cmap(cmap),
                      vmin=0.0, vmax=1.0, zorder=zorder + 1)


def add_colorbar(ax, mappable, label, fontsize=22):
    """Colorbar in an inset on the right of ``ax`` (core matplotlib only: a stale
    system mpl_toolkits can shadow the pip one and break append_axes)."""
    import matplotlib.pyplot as plt
    cax = ax.inset_axes([1.02, 0.0, 0.04, 1.0])
    cbar = plt.colorbar(mappable, cax=cax)
    cbar.set_label(label, fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize)
    return cbar


def finish_axes(ax, paths, margin=0.03, extra_points=None, pad=None):
    """Equal aspect, no axis frame, limits fitting every curve, the vertex disks
    (``pad`` µm around every point, default :func:`vertex_radius`) and
    ``extra_points``, plus ``margin`` x the drawing size."""
    xmin, xmax, ymin, ymax = paths.bounds()
    if extra_points is not None and len(extra_points):
        pts = np.asarray(extra_points, dtype=float).reshape(-1, 2)
        xmin, xmax = min(xmin, pts[:, 0].min()), max(xmax, pts[:, 0].max())
        ymin, ymax = min(ymin, pts[:, 1].min()), max(ymax, pts[:, 1].max())
    pad = vertex_radius(paths) if pad is None else pad
    pad += margin * max(xmax - xmin, ymax - ymin, 1e-9)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_graph(ax, paths, show_lengths=False, show_port_markers=False, show_labels=True,
               lead_orientations=None, vertex_labels=None, length_format=None, size=1.0,
               bond_linewidth=None, bond_color="black", lead_length=None):
    """Topology figure: bonds, vertices with labels, and optionally bond lengths,
    port markers and leads. Every size follows :func:`vertex_radius` (times
    ``size``); ``bond_linewidth`` None = :func:`auto_linewidth`. Returns the
    vertex radius (µm)."""
    t = paths.topology
    rv = vertex_radius(paths, size)
    rm = 0.42 * rv
    lead_length = default_lead_length(paths) if lead_length is None else lead_length
    lead_ends = []
    if lead_orientations:
        for lead in t.leads:
            u = lead_direction(lead_orientations, lead)
            if u is not None:
                lead_ends.append(t.positions[lead[0]] + lead_length * u)
    finish_axes(ax, paths, extra_points=lead_ends, pad=rv + (2 * rm if show_port_markers else 0.0))
    lw = auto_linewidth(ax, rv, size) if bond_linewidth is None else bond_linewidth
    draw_bonds(ax, paths, linewidth=lw, color=bond_color)
    if lead_orientations:
        draw_leads(ax, t, lead_orientations, lead_length, linewidth=0.8 * lw)
    draw_vertices(ax, t, rv, labels=vertex_labels if show_labels else False)
    if show_port_markers:
        draw_port_markers(ax, paths, rv, rm, lead_orientations=lead_orientations,
                          linewidth=float(np.clip(0.3 * lw, 0.3, 0.9)))
    if show_lengths:
        draw_lengths(ax, paths, 0.62 * rv, fmt=length_format,
                     avoid_radius=rv + (2 * rm if show_port_markers else 0.0))
    return rv
