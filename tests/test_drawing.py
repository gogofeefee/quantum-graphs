"""Bond drawing paths (quantum_graphs.plotting.drawing)."""

import numpy as np
import pytest

import quantum_graphs as qg
from quantum_graphs.core.topology import build_topology
from quantum_graphs.plotting.drawing import BondPaths


def test_curves_join_their_end_vertices():
    t = build_topology(**qg.layouts.bow_tie_graph())
    paths = BondPaths(t)
    for b, (i, p, j, q, L) in enumerate(t.bonds):
        c = paths.curve(b)
        assert np.allclose(c[0], t.positions[i]) and np.allclose(c[-1], t.positions[j])
        assert np.allclose(paths.directed_point(b + t.n_bonds, 0.0), t.positions[j])


def test_parallel_bonds_are_symmetric_arcs_through_the_old_virtual_vertices():
    t = build_topology(**qg.layouts.flower_graph())
    paths = BondPaths(t)
    for (i, j), group in t.parallel_groups().items():
        assert len(group) == 2
        mid = 0.5 * (t.positions[i] + t.positions[j])
        dist = np.hypot(*(t.positions[j] - t.positions[i]))
        offsets = [np.hypot(*(paths.point(b, 0.5) - mid)) for b in group]
        # middle of each arc 0.15 x the vertex distance away from the chord (default spacing)
        assert np.allclose(offsets, 0.15 * dist, rtol=1e-3)
        a, b = (paths.point(b, 0.5) - mid for b in group)
        assert np.allclose(a, -b, atol=1e-9 * dist)


def test_self_loops_are_drawn_with_their_length_and_point_apart():
    t = build_topology(**qg.layouts.double_ring())
    paths = BondPaths(t)
    for b in range(t.n_bonds):
        assert np.isclose(paths.drawn_length(b), t.length[b], rtol=1e-3)
    tips = [paths.point(b, 0.5) - t.positions[0] for b in range(2)]
    assert np.dot(tips[0], tips[1]) < 0                       # opposite directions


def test_arc_length_parametrisation_and_tangents():
    t = build_topology(**qg.layouts.bow_tie_graph())
    paths = BondPaths(t)
    b = next(g[0] for g in t.parallel_groups().values() if len(g) == 2)
    s = np.linspace(0, 1, 11)
    pts = paths.point(b, s)
    steps = np.hypot(*np.diff(pts, axis=0).T)
    assert np.allclose(steps, steps.mean(), rtol=2e-2)       # equal arc-length steps
    d = paths.directed_tangent(b, 0.5)[0]
    assert np.isclose(np.hypot(*d), 1.0)
    assert np.allclose(paths.directed_tangent(b + t.n_bonds, 0.5)[0], -d, atol=1e-6)


# -- figure elements: sizes from the drawing, labels that fit -----------------

def _closed(layout):
    return qg.ClosedDirectionalGraphs(**layout, couplings=0.5, wavelength_range=(1.50, 1.51))


def test_sizes_follow_the_drawing_not_the_bond_lengths():
    from quantum_graphs.plotting.drawing import vertex_radius
    lay = qg.layouts.bow_tie_graph()
    long = dict(lay, bonds=[b[:4] + (100.0 * b[4],) for b in lay["bonds"]])
    assert np.isclose(vertex_radius(_closed(lay).bond_paths), vertex_radius(_closed(long).bond_paths))
    # positions x 10 -> radius x 10 (same picture at any scale)
    big = dict(lay, vertex_positions=[(10 * x, 10 * y) for x, y in lay["vertex_positions"]])
    assert np.isclose(vertex_radius(_closed(big).bond_paths), 10 * vertex_radius(_closed(lay).bond_paths))


def test_vertex_labels_fit_in_their_disks_and_everything_stays_in_the_axes():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, PathPatch
    g = _closed(qg.layouts.flower_graph())
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    g.plot_graph(ax=ax, show_lengths=True, show_port_markers=True, vertex_labels="vertex {}")
    disks = [p for p in ax.patches if isinstance(p, Circle) and p.get_facecolor()[:3] == (0, 0, 0)]
    texts = [p for p in ax.patches if isinstance(p, PathPatch)]
    assert len(disks) == g.n_vertices
    for d in disks:
        inside = [t for t in texts if np.hypot(*(t.get_path().get_extents().p0 - d.center)) < d.radius]
        assert len(inside) == 1                               # its label, entirely in the disk:
        e = inside[0].get_path().get_extents()
        corners = np.array([[e.x0, e.y0], [e.x1, e.y0], [e.x0, e.y1], [e.x1, e.y1]])
        assert np.all(np.hypot(*(corners - d.center).T) <= d.radius)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for p in ax.patches:
        e = p.get_path().get_extents(p.get_patch_transform())
        assert x0 <= e.x0 and e.x1 <= x1 and y0 <= e.y0 and e.y1 <= y1
    plt.close(fig)


def test_vertex_label_options():
    from quantum_graphs.plotting.drawing import resolve_vertex_labels
    lay = qg.layouts.bow_tie_graph(open=True)
    lay.pop("lead_orientations")
    t = build_topology(**lay)
    assert resolve_vertex_labels(t) == [t.vertex_labels[v] for v in range(t.n_vertices)]
    assert resolve_vertex_labels(t)[0] == "A"
    assert resolve_vertex_labels(t, "v{}")[:2] == ["v0", "v1"]
    assert resolve_vertex_labels(t, {1: "x"})[:2] == ["A", "x"]
    assert resolve_vertex_labels(t, lambda v: 2 * v)[1] == "2"
    with pytest.raises(ValueError, match="vertex_labels"):
        resolve_vertex_labels(t, ["a", "b"])


def test_length_labels_of_crossing_bonds_do_not_overlap():
    # square with both diagonals: their middles coincide, the labels must move apart
    from quantum_graphs.plotting.drawing import place_length_labels, text_extent, _segment_distance
    pos = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    bonds = [(0, 0, 1, 0), (1, 1, 2, 0), (2, 1, 3, 0), (3, 1, 0, 1), (0, 2, 2, 2), (1, 2, 3, 2)]
    paths = BondPaths(build_topology(vertex_positions=pos, bonds=bonds))
    texts = [f"{L:.1f}" for L in paths.topology.length]
    where = place_length_labels(paths, texts, height=6.0, avoid_radius=5.0)
    caps = []
    for b, (xy, angle, h) in where.items():
        u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        half = max(0.5 * text_extent(texts[b], h)[0] - 0.5 * h, 0.0) * u
        caps.append((xy - half, xy + half, 0.5 * h))
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            a, e, r = caps[i]
            a2, e2, r2 = caps[j]
            assert _segment_distance(a, e, a2, e2) > r + r2


def test_large_self_loops_are_scaled_down_next_to_other_vertices():
    lay = dict(vertex_positions=[(0.0, 0.0), (100.0, 0.0)],
               bonds=[(0, 0, 1, 0, 120.0), (0, 1, 1, 1, 130.0), (1, 2, 1, 3, 5000.0), (0, 2, 0, 3, 2000.0)])
    paths = BondPaths(build_topology(**lay))
    reach = [np.max(np.hypot(*(paths.curve(b) - paths.topology.positions[paths.topology.bonds[b][0]]).T))
             for b in (2, 3)]
    assert max(reach) <= 0.8 * 100.0 + 1e-6
    assert np.isclose(paths.drawn_length(2) / paths.drawn_length(3), 2.5, rtol=1e-3)   # proportions kept
