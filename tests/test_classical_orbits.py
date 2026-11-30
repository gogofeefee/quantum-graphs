"""Classical Perron-Frobenius dynamics and periodic orbits."""

import numpy as np
import pytest

import quantum_graphs as qg


def classical(layout, save):
    return qg.DirectionalClassicalGraphs(**layout, couplings=0.5, **save)


def test_perron_frobenius_is_doubly_stochastic(save):
    g = classical(qg.layouts.flower_graph(), save)
    P = g.perron_frobenius()
    assert np.allclose(P.sum(axis=0), 1) and np.allclose(P.sum(axis=1), 1)
    rho = g.evolve_rho(g.basis_state(index=0), n_steps=11)
    assert np.isclose(rho.sum(), 1.0)
    assert np.allclose(g.invariant_measure(), 1.0 / g.topology.n_directed)


def test_ergodicity_and_mixing(save):
    fg, btg = classical(qg.layouts.flower_graph(), save), classical(qg.layouts.bow_tie_graph(), save)
    # one step = one bond traversal: FG has eigenvalue -1 (period two), BTG a gap
    # 1 - 1/sqrt(2) ≈ 0.29 (the values of the paper's supplementary material)
    assert fg.is_ergodic() and not fg.is_mixing()
    assert np.any(np.isclose(fg.perron_frobenius_spectrum()[0], -1.0))
    assert btg.is_ergodic() and btg.is_mixing()
    assert np.isclose(btg.spectral_gap(), 1 - 1 / np.sqrt(2), atol=1e-12)


def _brute_force_orbits(po, L_max):
    t = po.topology
    T, Ld, found = po.bond_transitions, t.directed_length, set()

    def dfs(start, cur, path, length):
        for nxt in T[cur]:
            if nxt == start:
                found.add(po._bracelet_min(tuple(path), t.reverse))
            if length + Ld[nxt] <= L_max:
                path.append(nxt)
                dfs(start, nxt, path, length + Ld[nxt])
                path.pop()
    for s in range(t.n_directed):
        if Ld[s] <= L_max:
            dfs(s, s, [s], Ld[s])
    return found


@pytest.mark.parametrize("layout", [qg.layouts.flower_graph(), qg.layouts.bow_tie_graph()])
def test_orbit_enumeration_matches_brute_force(layout, save):
    po = qg.PeriodicOrbits(**layout, ng=3.97, **save)
    orbits = po.find_orbits_up_to_length(1300.0, max_orbits=10**6, max_search_nodes=10**8)
    keys = {po._bracelet_min(r["path"], po.topology.reverse) for r in orbits.values()}
    assert keys == _brute_force_orbits(po, 1300.0) and po.orbits_complete
    for r in orbits.values():
        assert np.isclose(r["optical_length_um"], 3.97 * r["physical_length_um"])


def test_irreducible_orbits(save):
    po = qg.PeriodicOrbits(**qg.layouts.bow_tie_graph(), ng=1.0, **save)
    irr = po.find_irreducible_orbits()
    assert sorted(irr) == ["1-2-3", "1-4-5", "2-3-4-5", "2-5", "3-4"]


def test_truncated_orbit_search_warns(save):
    po = qg.PeriodicOrbits(**qg.layouts.flower_graph(), ng=1.0, **save)
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        po.find_orbits_up_to_length(3000.0, max_orbits=50)
    assert not po.orbits_complete


def test_drawing_helpers_of_the_arrows():
    from quantum_graphs.classical_graphs._utils import (_clip01, _format_float_for_name,
                                                        _is_number, _normalize, _perpendicular)
    assert np.allclose(_normalize([3.0, 4.0]), [0.6, 0.8])
    assert np.allclose(_normalize([0.0, 0.0]), [1.0, 0.0])           # degenerate direction
    assert np.allclose(_perpendicular([1.0, 2.0]), [-2.0, 1.0])
    assert _clip01(1.5) == 1.0 and _clip01(-1) == 0.0
    assert _is_number(np.float64(2)) and not _is_number("2")
    assert _format_float_for_name(1 / 3, ndigits=3) == "0.333"


def test_return_sum(save):
    fg, btg = classical(qg.layouts.flower_graph(), save), classical(qg.layouts.bow_tie_graph(), save)
    for g in (fg, btg):
        P = g.perron_frobenius()
        N = P.shape[0]
        res = g.return_sum()
        assert res["n_invariant"] == 1
        assert np.isclose(res["X"], res["X_direct"] + res["X_reversed"])
        # direct part from the spectrum: (1/N) Σ_{λ≠1} λ/(1 − λ) (Abel sum for the FG eigenvalue −1)
        lam = np.linalg.eigvals(P)
        lam = lam[np.abs(lam - 1) > 1e-9]
        assert np.isclose(res["X_direct"], np.real(np.sum(lam / (1 - lam))) / N, atol=1e-10)
    # mixing graph: the truncated sum converges to the resolvent form
    exact, trunc = btg.return_sum(), btg.return_sum(n_max=400)
    for key in ("X", "X_direct", "X_reversed"):
        assert np.isclose(trunc[key], exact[key], atol=1e-10)
    # one step: tr P − 1 and Σ_d P[rev d, d] − 1 (Π = uniform), by hand
    P, t = btg.perron_frobenius(), btg.topology
    d = np.arange(P.shape[0])
    one = btg.return_sum(n_max=1)
    assert np.isclose(one["X_direct"], (np.trace(P) - 1) / P.shape[0])
    assert np.isclose(one["X_reversed"], (P[t.reverse(d), d].sum() - 1) / P.shape[0])


def test_return_sum_limits():
    from quantum_graphs.classical_graphs.dynamics import classical_return_sum
    N = 6
    rev = (np.arange(N) + N // 2) % N
    # complete mixing in one step: P = Π, nothing returns in excess
    res = classical_return_sum(np.full((N, N), 1.0 / N), rev)
    assert abs(res["X"]) < 1e-12 and res["n_invariant"] == 1
    # two closed sectors (block-diagonal, non-uniform within sector 2): Π from left and right vectors
    from scipy.linalg import block_diag
    Q = np.array([[0.2, 0.7, 0.4], [0.3, 0.1, 0.5], [0.5, 0.2, 0.1]])   # column-stochastic, not doubly
    P = block_diag(np.full((2, 2), 0.5), Q, np.ones((1, 1)))
    res = classical_return_sum(P, rev)
    assert res["n_invariant"] == 3
    trunc = classical_return_sum(P, rev, n_max=300)
    assert np.isclose(trunc["X"], res["X"], atol=1e-10)
