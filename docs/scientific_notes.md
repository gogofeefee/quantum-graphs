# Scientific notes

Conventions, accuracy of the algorithms, and the places where a choice of
definition changes the numbers. Items marked **[open]** are choices that the
code makes explicitly but that a user should be aware of (they were not
changed, to keep published results reproducible).

## 1. Conventions

* Units: lengths in µm, vacuum wavelength λ in µm, k = 2π/λ in µm⁻¹.
* Phase accumulated on a bond: k n_eff(k) L. The group index
  n_g = n_eff + k dn_eff/dk is only used by the Weyl law (unfolding).
* Vertex matrices are indexed σ[port_out, port_in]; directional coupler:
  through amplitude √(1−C), cross amplitude i√C, no back-reflection.
* Directed-bond amplitudes are the amplitudes **arriving** at the end vertex
  (a = U a with U = D Σ). The field on bond (u, v), x measured from u:
  ψ(x) = a_{u→v} e^{i k n (x−L)} + a_{v→u} e^{−i k n x}.
* Open graphs: S[j, i] = amplitude out of lead j for unit amplitude into
  lead i; leads ordered as in `leads`. Losses can be
  modelled with a complex k (`k_imag`): every bond is attenuated by
  exp(−Im(k) n L).
* Self-loops and multiple bonds are ordinary bonds (2.0): the bond
  scattering matrix is indexed by ports, not by vertex pairs. Up to 1.0 they
  were split by virtual pass-through vertices (σ = [[0,1],[1,0]]), which did
  not change spectra, S or resonances (checked to ≤ 1e-13 when they were
  removed) but made U up to 4× larger and the classical step shorter (§6).

## 2. Closed spectrum

`compute_spectrum` finds the eigenphase crossings of the unitary U_s(k) of
each independent sector (`core/level_search.py`, `find_levels`, 2.0).

* **Counting.** U(k) has eigenvalues e^{iθ_j(k)}; with Σ independent of k,
  dθ_j/dk = n_g ⟨v_j|L|v_j⟩ > 0, so every eigenphase crosses each multiple of
  2π once, upwards, and the levels are these crossings. With Θ(k) =
  k n_eff Σ_d L_d + arg det Σ the continuous phase of det U, the counting
  function N(k) = Σ_j ⌊θ_j/2π⌋ = G(k) − #{φ_j < 0}, G = (Θ − Σ_j φ_j)/2π ∈ ℤ,
  needs only the principal eigenphases φ_j at k (no tracking through avoided
  crossings): the number of levels in (a, b] is N(b) − N(a), exact for any
  a < b, with multiplicity. The search is complete by construction;
  `LevelSearch.defect` (distance of G to an integer before rounding, ~1e-12)
  checks the lift of arg det Σ, unwrapped on the grid for k-dependent σ.
* **Location.** N on a grid of 2 points per mean spacing; one level per
  interval: Brent's method on the real secular function Z(k) = Π_j 2
  sin(θ_j/2) = (−1)^G Π_j 2 sin(φ_j/2) (|Z| = |det(I − U)|, sign change at
  each simple level), accuracy ~1e-15 µm⁻¹ (σ_min(I − U) ~ 1e-13 at the
  level); several levels: bisection on N until they are isolated.
* **Degeneracy** = number of eigenphases crossing at the same k (bisection
  down to max(tol, 4ε|k|), then crossings closer than 1e-9 mean spacings
  merged), times 2 for partner sectors (§4). Two loops of 300 µm on a
  Neumann vertex: multiplicity 3 every other level; lengths 300 and 300 +
  1e-7 µm: the triplets split into levels 1e-9 µm⁻¹ apart, all found.
* **Cost.** ~12 eigenvalue decompositions per level (flower graph over
  1.48–1.64 µm, 837 levels: 1.4 s).
* **Limits.** U must be unitary (a lossy closed graph raises ValueError: its
  zeros are complex, see `core/zero_search.py`). A σ(k) varying fast enough
  to make an eigenphase decrease gives a negative count (warning): the
  levels are then the net crossings.
* **Before 2.0** (up to reference_v7): σ_min(I − U) on `N_scan` grid points,
  each local minimum refined by bounded Brent minimisation. scipy's
  `fminbound` stops at ~sqrt(ε)|k| whatever `xatol`, so the levels were only
  accurate to ~4e-8 µm⁻¹ (σ_min ~ 1e-5 at the level, 2e-4 of a mean
  spacing); two levels closer than ~2 grid steps merged; degeneracy =
  singular values ≤ `nullity_tol` (1e-4). Same levels and multiplicities in
  every reference case and in the paper spectra.
* Single-ring test: levels agree with 2πm/(nL) to 1e-15 µm⁻¹.

## 3. Resonances (open graphs)

* **Search** (`core/zero_search.py`, 2.0). `find_resonances` returns the poles
  inside the rectangle R = [k_min, k_max] × [im_min, im_max], sector by
  sector (one sector per pair of reciprocal partners, multiplicity known by
  construction, §4). For each sector the zeros of det(I − U_s) in R are first
  counted by the argument principle (below), in sub-windows of ~20 resonances.
  Newton's method on log det, k ← k − 1/(d/dk log det(I − U_s)),
  d/dk log det = −tr((I − U_s)⁻¹ U_s'), runs batched from a lattice of seeds
  (4 per mean spacing Δ in Re k and Im k, at least the middle row of R;
  steps capped at Δ; stop at |step| ≤ 1e-14 |k|); converged points with
  σ_min ≤ `eps_accept` are zeros, points closer than 1e-6 Δ the same zero.
  In every sub-window where fewer zeros are found than counted, Newton is run
  again on det(I − U_s)/Π_i (k − z_i)^{m_i} (deflation: the zeros found repel
  the iterates) from a lattice twice as dense, up to `max_rounds` rounds.
  Newton converges quadratically to a simple zero (1e-15) and linearly to a
  double one. Zeros found below im_min are left out with a warning (the
  rectangle cuts through the resonances). Benchmark (flower graph, 1.48–1.64
  µm, im_min = −1e-4): 828 resonances, identical to the 2D grid search of
  2.0.dev0 (≤ 1.8e-15), in ~1 s instead of 90 s; one seed per 4 Δ still
  finds all 828 after 3 deflation rounds.
  History: up to 2.0.dev0 the search minimised σ_min(I − U) on an N_re × N_im
  grid (L-BFGS-B then Nelder-Mead from every grid minimum) over the whole U,
  then assigned each root to a sector; close pairs merged below ~2 grid
  steps. Before reference_v6 the Nelder-Mead stage was unbounded: on the
  flower graph it returned 9 resonances at Im k = −1.004e-4 … −1.050e-4
  < im_min; on the rings of the reference set, whose resonances all lie
  below im_min, it returned them, plus two roots far outside the window
  (Re k = 3.456, −0.610), and missed one.
* **Dispersion off the real axis** (2.0, reference_v7). n_eff is given on the
  real axis; at k = x + iy the model uses n_eff(x) + iy n_eff'(x)
  (n_eff' by central differences), so that the phase k n_eff L is holomorphic
  up to O(y n_eff''). A resonance of a ring of round-trip transmission t then
  has Im k ≈ ln t/(n_g L), the width of the dip of |S| or of the group delay
  on the real axis (checked: phase slope of S on a dispersive ring gives
  |Im k| = 7.80e-5 vs ln t/(n_g L) = 7.83e-5). Up to 2.0.dev0 U(k) used
  n_eff(Re k): Im k ≈ ln t/(n_eff L), too large by n_g/n_eff (×1.133 for the
  dispersive flower graph of the reference set);
  Re k is unchanged to ~1e-9. S(k), σ_min and caches at complex k (k_imag ≠ 0)
  of graphs with a dispersive index change accordingly (cache parameter
  `index_continuation`). Vertex matrices σ(k) are still evaluated at Re k.
* **Completeness certificate** (`core/argument_principle.py`, 2.0). The number
  of zeros of det(I − U_s) in R, with multiplicity, is
  (1/2π) Δ arg det(I − U_s) along the boundary of R (argument principle).
  `find_resonances` counts it for each independent sector in sub-windows of
  ~20 resonances of the Weyl law, drives the deflation with it and warns
  where it still differs from the zeros found, so a missed zero or a wrong
  multiplicity is detected and located (`graph.resonance_counts`). The
  contour is sampled adaptively: bisection until the phase step and
  h |d log det/dk| are both ≤ π/8 (the second condition catches a double
  zero or a close pair near the contour, which turns the phase by 2π within
  one interval: without it, the single-access ring with the lower edge
  2e-6 below its double poles counted 135 of 200), from 32 samples per 2π of
  Σ_d n_g L_d Δk. Flower graph over 1.48–1.64 µm: ~6×10⁴ determinants and
  log-derivatives, 0.4 s; 828 counted = 828 found for im_min = −1e-4, 837 for
  im_min = −1e-3 (Weyl: 837.2). For im_max ≥ 0 the upper edge is
  raised to im_max + (im_max − im_min)/10 so that real roots (bound states in
  the continuum of a sector without leads) are not on the contour; a passive
  graph (‖Σ‖ ≤ 1) has no zero with Im k > 0. With a dispersive index
  det(I − U) is F∘φ with F holomorphic and φ(x + iy) = (x + iy)(n_eff(x) +
  iy n_eff'(x)) holomorphic up to O(y n_eff''), of Jacobian n_g² + O(y) > 0:
  the winding is the topological degree and counts the zeros of the function
  the search solves, with multiplicity (checked on the dispersive flower graph
  and on a ring with a linear index, whose poles are known exactly). Up to
  2.0.dev0, with n_eff(Re k), the same argument held with Jacobian n_eff n_g.
  `count_resonances(im_min, im_max)` gives the count alone, e.g. to choose
  im_min before a search.
* **Weyl law for resonances.** det(I − U_s) is an exponential polynomial in k
  whose longest term det(Σ_s) Π_d e^{i k n_eff L_d} has the length L_s of the
  sector: if det(Σ_s) ≠ 0 the resonances of the window, all Im k together,
  number (L_s/2π) ∫ n_g dk up to a bounded number. `find_resonances` warns
  when the count in R departs from it by more than max(5 %, 3) (sectors with
  ≥ 20 expected resonances): broader resonances lie below im_min, or n_g is
  inconsistent with n_eff. If det(Σ_s) = 0 (a vertex whose Σ_αα block is
  singular, e.g. a Neumann vertex with as many leads as bonds) the count is
  non-Weyl (smaller) and no check is made.
* Single-access ring test: poles agree with (2πm + i ln √(1−C)) / (n L) to
  1e-15.
* `find_experimental_resonances` keeps the peaks of d²T/dk² above
  `amp_threshold` (default 0: every positive-curvature peak), an **absolute**
  value in µm². A peak height scales as T_peak / Γ² (Γ the linewidth in k),
  so the useful scale depends on the graph and on k_imag, not on n_points
  once the line shapes are resolved; the log prints the range of heights
  found. A relative threshold would be dominated by the narrowest line, so
  none is offered; check the three-panel figures.
* S(k) caches: a cache of a wider window is only reused (by linear
  interpolation) if its grid is at least as fine as the requested one; the
  interpolated result is never written back.

## 4. Spectral statistics

* **Sectors** (`quantum_graphs.core.sectors`, 2.0). The strongly connected
  components of the transition pattern Σ_αα[d', d] ≠ 0 (sampled at 9
  wavenumbers of the window) split U(k) into blocks U_s: block diagonal for a
  closed lossless graph (a unitary block-triangular matrix is block diagonal),
  block triangular for an open one; in both cases det(I − U) = Π det(I − U_s).
  A directed bond that cannot come back to itself carries no level and
  belongs to no sector. If Σ restricted to sector s satisfies
  Σ[r(d), r(d')] = Σ[d', d] (r = reversal of a directed bond; true for
  symmetric vertex matrices), U on the reversed bonds r(s) is a permuted
  transpose of D-similar U_s: same spectrum. r(s) = s: time-reversal symmetry
  inside the sector (GOE expected); r(s) ≠ s: two partner sectors, all their
  levels doubly degenerate, no time-reversal symmetry inside each (GUE
  expected). Measured: double ring and single ring = two partner sectors;
  flower and bow-tie graphs (closed and open), tetrahedron = one
  self-reverse sector.
* **Spectrum per sector.** `compute_spectrum` searches one sector of each pair
  of partners; the multiplicity of a level is (number of sectors sharing the
  spectrum) × (number of eigenphases of U_s crossing there, §2). `find_resonances`
  does the same in the complex plane (2.0; it searched the whole U and
  assigned each resonance to the sector of smallest σ_min(I − U_s) before).
  A level degenerate *inside* a sector (geometric symmetry, accidental
  near-degeneracy) is reported by a warning: it gives zero spacings.
  Before 2.0 the degeneracy was measured only, and a single level found with
  g = 1 among pairs (merged pair, window edge) switched the whole analysis to
  the expanded spectrum, silently.
* **Unfolding**: x_i = N(k_i) − N(k_1), N(k) = (L_sel/2π) ∫ n_g dk, with
  L_sel the summed length of the directed bonds of the selected sectors. The
  default selection is the desymmetrised spectrum (one sector per pair of
  partners; for the double ring L_sel = L, the "Weyl × 1/2" of 1.0); an
  explicit `spectrum` (measured peaks) is unfolded with the same L_sel, so
  give each degenerate pair once. Statistics assume unit mean spacing;
  `quantum_graphs.stats.mean_spacing` checks it. Values are those of 1.0 for
  every reference graph (reference_v5).
* **Thresholds.** One degeneracy threshold, `NULLITY_TOL` = 1e-4 on the
  singular values of I − U(k*), for the spectra and the resonances; the
  eigenvectors of a level of a computed spectrum (entropy, IPR, figures) use
  its stored multiplicity. Up to 1.0 the open-graph wavefunctions used a
  relative threshold of 1e-3, so a resonance could be simple in the
  statistics and degenerate in the entropy (no reference value changed).
* NNSD histograms use `density=True` over the plotted range `xlim`: if
  spacings exceed `xlim[1]`, the histogram is renormalised to that range.
* Σ²(L): windows on a uniform grid of step `L_step`. The GOE/GUE tables
  (Barbara Dietz) agree with the exact Dyson-Mehta formula
  Σ² = L − 2∫(L−r)Y₂ to within 2.2 % (L = 0.5) and 0.7 % (L = 10).
* **Δ₃(L) [open].** The package estimator (`windows="level"`, historical
  default) starts one window on each unfolded level (the level itself is
  excluded). The textbook Dyson-Mehta Δ₃ averages over uniformly placed
  windows (`windows="uniform"`). The two differ for L ≲ 3. Measured on 30
  GOE matrices (N = 600, central half):

  | L | level windows | GOE table | uniform windows | exact Dyson-Mehta |
  |---|---|---|---|---|
  | 1 | 0.039 | 0.039 | 0.060 | 0.0605 |
  | 2 | 0.089 | 0.089 | 0.102 | 0.1024 |
  | 5 | 0.168 | 0.169 | 0.173 | 0.1738 |
  | 10 | 0.234 | 0.235 | 0.235 | 0.2357 |

  The level-anchored estimator is therefore consistent with the GOE/GUE
  tables used in the figures (so the comparison data vs theory is
  apples-to-apples), but both differ from the standard Δ₃ at small L, which
  matters when comparing with values from the literature. Use
  `windows="uniform"` with `stats.delta3_dyson_mehta` for the standard
  definition. The Poisson curve L/15 is the same in both conventions.
  **Decision (author, 2026-10-24):** the level-anchored estimator with the
  Monte-Carlo RMT tables of Barbara Dietz remains the reference; the uniform
  estimator and the analytic curves are kept as a cross-check.
* The closed form used for Δ₃ in one window equals the least-squares
  definition to numerical precision (tested).

## 5. Wavefunction measures

Decided by the author (2026-10-24, plan validated 2026-10-26), implemented in
`quantum_graphs.stats.localization` (reference_v3). Before, the measures were
computed on the virtualised half-bonds, from one arbitrary eigenvector.

* **Bonds.** The distribution is p_b = I_b / Σ I_b over the N_b bonds, with
  I_b = |a_{u→v}|² + |a_{v→u}|², the two amplitudes arriving at the end
  vertices of bond b = (u, v) (directed bonds b and b + N_b). Up to 1.0 the
  same quantity was computed through `physical_bond_arrivals` on the
  virtualised graph; the values are unchanged (reference_v4). At complex k
  the arrival convention makes the result independent of a pass-through
  vertex inserted on the bond (tested).
* I_b is an **intensity**, not an energy (which would be ∝ L_b I_b), as in
  the THG measurement, where p_b is the mean intensity on each branch.
* S_norm = −Σ p_b ln p_b / ln N_b ∈ [0, 1]; IPR = N_b Σ p_b² ∈ [1, N_b]
  (1 when uniform). The unnormalised Σ p_b² ∈ [1/N_b, 1], often quoted in
  the literature, is IPR / N_b. S_norm is undefined (NaN) for one bond.
* **Degenerate levels** (multiplicity g): the eigenvectors returned by the
  SVD are an arbitrary, LAPACK-dependent basis of the eigenspace. The
  intensity is the diagonal of the eigenspace projector divided by g,
  (1/g) Σ_m |a_b^(m)|², i.e. the maximally mixed state of the level; it is
  basis-independent and equals |a_b|² for g = 1. Each level counts once in
  `plot_entropy` / `plot_ipr`. **Caveat:** the entropy is concave, so the
  entropy of this average is ≥ the average entropy of any basis: degenerate
  levels look at least as delocalised as any choice of eigenvectors would
  make them. Alternatives (a symmetry-adapted basis, excluding degenerate
  levels) were discussed and not retained. For directional-coupler graphs
  whose levels are doubly degenerate (two counter-propagating sectors),
  the intensity per bond is the same for every vector of the eigenspace, so
  the choice does not matter there.
* Open graphs: the null space of I − U_b(k) at a resonance has the
  multiplicity found by `find_resonances` (§4); a nearly degenerate pair of
  resonances closer than the threshold is treated as one degenerate level.
* Paper BTG (tl = 85 µm, closed model, 110 levels in 1520–1540 nm):
  S_norm = 0.89 ± 0.04; going from half-bonds to physical bonds changes
  S_norm and the IPR by less than their error bars. For a graph
  whose bonds are all split in two (closed flower graph),
  S(half-bonds) = S(physical) + ln 2 exactly.
* Before 2026-10-24 `compute_wavefunction` returned the complex conjugate of
  the eigenvector; |a|² (all figures, entropy, IPR) was unaffected.

## 6. Classical dynamics

P = |Σ_αα|² ignores bond lengths: one step = one bond traversal. Up to 1.0
the virtual vertices made a multiple bond take 2 steps and a self-loop 4,
which changed the classical spectrum (BTG gap 0.121 instead of 1 − 1/√2 ≈
0.293; FG eigenvalues ±i instead of −1). The paper's supplementary material
(Δ_BTG ≈ 0.29, FG eigenvalue −1) was computed without virtual vertices and
agrees with 2.0. For unitary vertex
matrices P is doubly stochastic and the uniform vector is invariant.
Ergodicity is tested as "eigenvalue 1 is simple" and mixing as "all other
eigenvalues have modulus < 1" (tolerance 1e-10).

**Return sum.** `return_sum` gives X = X_direct + X_reversed =
(1/2B) tr[(1 + T) G], T the bond reversal and G the non-stationary part of
Σ_{n≥1} Pⁿ: G = (1 − P + Π)⁻¹ − 1, Π the spectral projector on the eigenvalue
1 (right and left eigenvectors, every invariant sector). X_direct is the
excess probability of returning to the same directed bond, X_reversed to its
reverse (zero when the two directions lie in different sectors, e.g.
orientable graphs). X depends on the wiring and the couplings, not on the bond
lengths. For a mixing P, G = Σ_{n≥1} (Pⁿ − Π) (the `n_max` truncation, orbits
of ≤ n_max bonds); with other eigenvalues of modulus 1 (flower graph, −1) the
series does not converge and the resolvent is its Abel sum, so X_direct =
(1/2B) Σ_{λ≠1} λ/(1 − λ) over the eigenvalues of P. In Gnutzmann, Keating &
Piotet, Ann. Phys. 325, 2595 (2010) (arXiv:1005.1026), the inverse
participation ratio of the eigenfunctions tends to 2 + 2X (time-reversal
symmetric graphs) in the limit of many bonds (their eq. 251); for graphs of ~10 bonds this
limit is not reached and X should be read as an ordering of the graphs, not as
a prediction of the IPR value.

## 7. Periodic orbits

Orbits are closed walks on directed bonds obeying the coupler rule (enter on
one arm, leave on the other). Before 2026-10-24,
`find_orbits_up_to_length(L_max)` missed every orbit of length between
L_max − (its shortest bond) and L_max (9 of 99 flower-graph orbits up to
1500 µm); the enumeration is now tested against brute force. Searches stopped
by `max_orbits` / `max_search_nodes` raise a warning and set
`orbits_complete = False`. An irreducible orbit visits no vertex twice; up to
1.0 the rule also counted the virtual vertices, which is equivalent
(traversing a bond twice means leaving one of its end vertices twice): the
catalogues of reference_v4 are those of reference_v3. Names "1-4[a]",
"1-4[b]" of orbits sharing a vertex sequence follow the search order, which
depends on the bond order.
