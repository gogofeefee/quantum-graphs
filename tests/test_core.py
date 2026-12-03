"""Topology construction, validation and vertex matrices."""

import numpy as np
import pytest

import quantum_graphs as qg
from quantum_graphs.core.topology import build_topology
from quantum_graphs.core.vertices import directional_coupler_matrix, neumann_matrix


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

def test_double_ring_has_two_self_loops_and_no_extra_vertex():
    t = build_topology(**qg.layouts.double_ring())
    assert (t.n_vertices, t.n_bonds, t.n_directed) == (1, 2, 4)
    assert np.isclose(t.total_length, 2 * np.pi * (100 + 100 / np.sqrt(2)))
    assert list(t.valency) == [4]


def test_flower_graph_directed_bond_indexing():
    t = build_topology(**qg.layouts.flower_graph())
    assert (t.n_bonds, t.n_directed) == (10, 20)
    B = t.n_bonds
    for d in range(t.n_directed):
        r = t.reverse(d)
        assert abs(r - d) == B and t.reverse(r) == d
        assert (t.src_vertex[r], t.src_port[r]) == (t.dst_vertex[d], t.dst_port[d])
        assert t.bond_of(d) == t.bond_of(r) == d % B and t.is_forward(d) == (d < B)
        assert t.directed_length[d] == t.directed_length[r] == t.length[t.bond_of(d)]
        assert t.directed(t.src_vertex[d], t.src_port[d], t.dst_vertex[d], t.dst_port[d]) == d
        assert t.leaving(t.src_vertex[d], t.src_port[d]) == d
        assert t.arriving(t.dst_vertex[d], t.dst_port[d]) == d
    assert np.isclose(t.total_length, 1599.62, atol=1e-2)
    # five pairs of parallel bonds
    assert sorted(len(g) for g in t.parallel_groups().values()) == [2] * 5


def test_bond_without_length_uses_the_euclidean_distance():
    t = build_topology([(0, 0), (3, 4)], [(0, 0, 1, 0), (0, 1, 1, 1, 7.0)])
    assert np.allclose(t.length, [5.0, 7.0])
    assert t.bonds[0] == (0, 0, 1, 0, 5.0)


@pytest.mark.parametrize("bonds, leads, message", [
    ([(0, 0, 0, 2, 1.0), (0, 1, 0, 2, 1.0)], (), "used twice"),
    ([(0, 0, 0, 0, 1.0)], (), "to itself"),
    ([(0, 0, 0, 2, 1.0), (0, 1, 0, 3, 1.0)], [(0, 1)], "used twice"),
    ([(0, 0, 0, 2, 1.0), (0, 1, 1, 3, 1.0)], (), "no such vertex"),
    ([(0, 0, 0, 3, 1.0)], (), r"ports \[1, 2\] are not connected"),
    ([(0, 0, 0, 2, -1.0), (0, 1, 0, 3, 1.0)], (), "> 0"),
    ([(0, 0, 0, 2)], (), "zero Euclidean length"),
    ([(0, 0, 0)], (), "must be"),
])
def test_invalid_bonds_raise(bonds, leads, message):
    with pytest.raises(ValueError, match=message):
        build_topology([(0, 0)], bonds, leads)


def test_leads_allowed_only_on_request():
    layout = qg.layouts.ring_with_access(n_access=2)
    t = build_topology(layout["vertex_positions"], layout["bonds"], layout["leads"])
    assert t.leads == ((0, 0), (0, 2), (1, 0), (1, 2))
    assert t.lead_index(1, 0) == 2 and t.leaving(1, 0) is None
    with pytest.raises(ValueError, match="closed graphs"):
        build_topology(layout["vertex_positions"], layout["bonds"], layout["leads"],
                       allow_leads=False)


def test_remove_access_coupler_matches_the_closed_bow_tie():
    closed = qg.layouts.remove_access_coupler(qg.layouts.bow_tie_graph(open=True))
    ref = qg.layouts.bow_tie_graph()
    assert closed["vertex_positions"] == ref["vertex_positions"]
    assert [b[:4] for b in closed["bonds"]] == [b[:4] for b in ref["bonds"]]
    assert np.allclose([b[4] for b in closed["bonds"]], [b[4] for b in ref["bonds"]])
    assert "leads" not in closed


def test_as_dict_rebuilds_the_same_topology():
    t = build_topology(**qg.layouts.closed(qg.layouts.flower_graph(open=True)),
                       leads=[(0, 0), (0, 2)])
    t2 = build_topology(**t.as_dict())
    assert t2.bonds == t.bonds and t2.leads == t.leads
    assert np.array_equal(t2.positions, t.positions)


def test_vertex_labels_start_at_1_and_mark_the_access_couplers():
    def labels(layout):
        return build_topology(layout["vertex_positions"], layout["bonds"],
                              layout.get("leads", ())).vertex_labels
    assert labels(qg.layouts.bow_tie_graph()) == {v: str(v + 1) for v in range(5)}
    # open graph: access coupler "A", the others keep their closed-graph labels
    assert labels(qg.layouts.bow_tie_graph(open=True)) == {0: "A", 1: "1", 2: "2", 3: "3",
                                                           4: "4", 5: "5"}
    assert labels(qg.layouts.ring_with_access(n_access=2)) == {0: "A1", 1: "A2"}


# ---------------------------------------------------------------------------
# Vertex matrices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("C", [0.0, 0.3, 0.5, 1.0])
def test_directional_coupler_is_unitary_symmetric_without_reflection(C):
    s = directional_coupler_matrix(C)
    assert np.allclose(s.conj().T @ s, np.eye(4))
    assert np.allclose(s, s.T)                       # reciprocity
    assert np.allclose(s[:2, :2], 0) and np.allclose(s[2:, 2:], 0)
    assert np.isclose(abs(s[3, 0]) ** 2, C)          # power cross-coupling


def test_coupling_out_of_range_raises():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        directional_coupler_matrix(1.2)
    with pytest.raises(ValueError):
        directional_coupler_matrix(lambda k: 1.5)(4.0)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_neumann_matrix_is_unitary(n):
    s = neumann_matrix(n)
    assert np.allclose(s.conj().T @ s, np.eye(n))


WINDOW = dict(wavelength_range=(1.50, 1.51))


def test_wrong_vertex_matrix_shape_raises(save):
    with pytest.raises(ValueError, match="shape"):
        qg.ClosedGraphs(**qg.layouts.tetrahedron(), vertex_matrices=np.eye(4), **WINDOW, **save)


def test_non_unitary_vertex_matrix_warns(save):
    with pytest.warns(RuntimeWarning, match="not unitary"):
        qg.ClosedGraphs(**qg.layouts.tetrahedron(), vertex_matrices=0.9 * neumann_matrix(3),
                        **WINDOW, **save)


def test_coupling_list_and_dict(save):
    layout = qg.layouts.flower_graph()
    g1 = qg.ClosedDirectionalGraphs(**layout, couplings=[0.5, 0.3, 0.5, 0.7, 0.5], **WINDOW, **save)
    g2 = qg.ClosedDirectionalGraphs(**layout, couplings={0: 0.5, 1: 0.3, 2: 0.5, 3: 0.7, 4: 0.5},
                                    **WINDOW, **save)
    assert np.allclose(g1.U(4.0), g2.U(4.0))
    with pytest.raises(ValueError, match="Missing coupling"):
        qg.ClosedDirectionalGraphs(**layout, couplings={0: 0.5}, **WINDOW, **save)


def test_wavelength_range_is_required_and_checked(save):
    layout = qg.layouts.flower_graph()
    with pytest.raises(TypeError, match="wavelength_range"):
        qg.ClosedDirectionalGraphs(**layout, couplings=0.5, **save)
    with pytest.raises(ValueError, match="lambda_min < lambda_max"):
        qg.ClosedDirectionalGraphs(**layout, couplings=0.5, wavelength_range=(1.6, 1.5), **save)


def test_construction_writes_nothing_until_the_first_save(tmp_path):
    out = tmp_path / "out"
    g = qg.ClosedDirectionalGraphs(**qg.layouts.flower_graph(), couplings=0.5, **WINDOW,
                                   save_path=str(out))
    fig, _ = g.plot_graph()
    assert not out.exists()
    fig.savefig(g.figure_path("graph.png"))
    assert (out / "graph_parameters.txt").exists() and (out / "graph.png").exists()


def test_open_graph_access_couplings(save):
    layout = qg.layouts.flower_graph(open=True)
    g = qg.OpenDirectionalGraphs(**layout, couplings=0.5, access_couplings=0.3, **WINDOW, **save)
    h = qg.OpenDirectionalGraphs(**layout, couplings={v: (0.3 if v == 0 else 0.5) for v in range(6)},
                                 **WINDOW, **save)
    assert np.allclose(g.S(4.0), h.S(4.0))
    ks = np.array([4.0, 4.01 - 1e-5j])
    assert g.S(ks).shape == (2, 2, 2) and np.allclose(g.S(ks)[1], g.S(ks[1]))


def test_from_port_map_converts_the_1_0_description():
    vp = [(0.0, 0.0), (3.0, 4.0)]
    port_map = [[None, (1, 0), (1, 1), None], [(0, 1), (0, 2)]]
    out = qg.layouts.from_port_map(vp, port_map, {((1, 1), (0, 2)): 7.0})
    assert out["bonds"] == [(0, 1, 1, 0), (0, 2, 1, 1, 7.0)]
    assert out["leads"] == [(0, 0), (0, 3)]
    t = build_topology(**out)
    assert np.allclose(t.length, [5.0, 7.0])


def test_save_path_can_be_redirected(tmp_path):
    g = qg.ClosedDirectionalGraphs(**qg.layouts.flower_graph(), couplings=0.5, **WINDOW,
                                   save_path=str(tmp_path / "a"))
    g.save_path = tmp_path / "b"
    assert g.figure_path("graph.png") == tmp_path / "b" / "graph.png"
    assert not (tmp_path / "a").exists()
    assert (tmp_path / "b" / "graph_parameters.txt").exists()


def test_parameter_file_describes_the_graph(save):
    g = qg.OpenDirectionalGraphs(**qg.layouts.bow_tie_graph(open=True), couplings=0.5,
                                 access_couplings=0.3, neff=lambda k: 3.9 + 0.01 * k, **WINDOW,
                                 **save)
    text = (g.save_path / "graph_parameters.txt").read_text(encoding="utf-8")
    assert text.startswith("### Open Quantum Graph Parameters ###")
    assert f"Physics fingerprint: {g.fingerprint}" in text
    assert f"Bonds: {g.n_bonds}" in text and f"Leads: {g.n_leads}" in text
    assert "Effective index neff: function of k" in text and "3.9 + 0.01 * k" in text
    assert "+0.836660+0.000000j" in text                      # √(1 − 0.3) of the access coupler
    assert all(f"{b}: " in text for b in range(g.n_bonds))
    po = qg.PeriodicOrbits(**qg.layouts.bow_tie_graph(), ng=3.97, **save)
    po.save_path = g.save_path / "orbits"
    assert "Vertex model: directional coupler" in (po.save_path / "graph_parameters.txt").read_text()


def test_figures_are_left_to_the_caller(save):
    import matplotlib.pyplot as plt
    g = qg.ClosedDirectionalGraphs(**qg.layouts.flower_graph(), couplings=0.5, **WINDOW, **save)
    mine = plt.figure()
    fig, ax = g.plot_graph()
    assert sorted(plt.get_fignums()) == sorted([mine.number, fig.number])   # nothing closed
    fig2, (a, b) = plt.subplots(1, 2)
    assert g.plot_graph(ax=b) == (fig2, b)                    # drawn into the caller's axes
    with pytest.raises(KeyError, match="show"):
        qg.set_options(show=False)                            # the option no longer exists


def test_mpb_indices_are_interpolated(tmp_path):
    from pathlib import Path
    from quantum_graphs.dispersion import apply_index_scaling, load_mpb_indices, plot_mpb_indices_vs_k
    folder = Path(__file__).parents[1] / "data/mpb/shallow_etched_si_on_sio2_w0.40_h0.22_rib0.08"
    out = load_mpb_indices(folder / "neff_vs_kvac_band1_full.npz",
                           folder / "group_index_vs_kvac_band1_full.npz")
    k_neff, neff_raw, neff, k_ng, ng_raw, ng = out
    assert np.allclose(neff(k_neff), neff_raw) and np.allclose(ng(k_ng), ng_raw)
    k = np.linspace(3.9, 4.2, 200)                       # n_g = n_eff + k dn_eff/dk
    assert np.max(np.abs(ng(k) - (neff(k) + k * np.gradient(neff(k), k)))) < 0.02
    neff2, ng2 = apply_index_scaling(neff, 3.0, scale=1.1)
    assert np.isclose(neff2(4.0), 1.1 * neff(4.0)) and ng2 == pytest.approx(3.3)
    fig, axes = plot_mpb_indices_vs_k(*out, n_plot=500)
    assert len(axes) == 2
    import matplotlib.pyplot as plt
    _, two = plt.subplots(2, 1)
    assert plot_mpb_indices_vs_k(*out, n_plot=50, axs=two)[1] == tuple(two)
    with pytest.raises(FileNotFoundError):
        load_mpb_indices(tmp_path / "missing.npz", folder / "group_index_vs_kvac_band1_full.npz")
    np.savez(tmp_path / "bad.npz", k=[1.0], n=[2.0])
    with pytest.raises(KeyError, match="k_vac"):
        load_mpb_indices(tmp_path / "bad.npz", folder / "group_index_vs_kvac_band1_full.npz")
