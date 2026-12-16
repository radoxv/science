# Mathematical Laws and Independent Oracles

Each module in `radoxv/science` pairs native unit and negative boundary tests
with a deterministic law suite (`*_laws_test.v`) using pinned seeds and
independent oracles that do not reuse production internals.

## `science.sparse`

- **Dense oracle refinement:** for generated random sparse matrices and vectors
  across CSR, CSC, and COO, `A.mul_vec_into(x, mut dst)` and
  `A.mul_trans_vec_into(x, mut dst)` match dense `linalg.gemv_into` on
  `A.to_dense(.row_major)` within strict floating-point tolerance.
- **Format round-trip identity:** `COO -> CSR -> CSC -> CSR` and
  `(A^T)^T == A` preserve exact shape, `nnz`, sorted index invariants, and
  element values.
- **Duplicate normalization & COO reference oracle:** `.sum` equals the sum of
  duplicate values at each `(row, col)` independent of insertion permutation
  (within compensated float error); `.replace` retains the last inserted entry;
  `.reject` fails closed without mutating builder state. An independent
  reference COO normalizer verifies bit-for-bit `row_ptr`/`col_idx`/`values`
  and `col_ptr`/`row_idx`/`values` parity across rectangular, empty-row,
  dense-row, duplicate, `-0.0`, and `zero_drop` boundary cases.
- **SELL-C-sigma differential oracle (`SellMatrix` vs `Csr`):** across
  rectangular, non-multiple-of-`C`, empty-row, and skewed power-law matrices
  for `C in {1, 4, 8, 16}` and `sigma in {1, 8, 64}`, `SellMatrix.mul_vec_into`,
  `SellMatrix.mul_trans_vec_into`, `get`, and `to_csr()` match `Csr` bit-for-bit
  under both `.strict` and `.approx`, with `padding_ratio >= 1.0` and zero
  padding-slot multiplication under `.propagate` non-finite inputs.
- **Preconditioner identity:** for diagonal SPD matrices, Jacobi and ILU(0)
  satisfy `M * apply(r) == r` to machine precision; SSOR satisfies symmetry for
  symmetric SPD `A` and `0 < omega < 2`.
- **Error atomicity:** rejected `add`, NaN `mul_vec_into`, overlap-denied
  `mul_vec_into`, and singular `new_preconditioner` leave existing state and
  `dst` bit-for-bit unchanged.

## `science.solvers`

- **Residual verification:** every `.converged` linear solve satisfies
  `||b - A*x||_2 <= abs_tol + rel_tol * ||b||_2` verified independently via
  `Csr.residual_l2`.
- **SPD vs non-SPD discrimination:** CG matches dense `linalg.solve(..., .cholesky)`
  on SPD systems and fails closed with `.not_spd` whenever non-positive
  curvature ($p^T A p \le 0$) is encountered along explored Krylov directions
  (without mutating `dst`).
- **ODE convergence order & analytical oracles:**
  - RK4 exhibits 4th-order global error reduction ($h \to h/2$ reduces error
    by $\approx 16\times$) on $y' = -y$ ($y(t) = e^{-t}$) and harmonic
    oscillator $y'' = -y$.
  - Adaptive Dormand-Prince RK45 respects `Tolerance` on non-stiff systems and
    conserves harmonic oscillator energy within tolerance.
  - Implicit Backward Euler remains stable on stiff decay $y' = -1000 y$ at
    step sizes where explicit methods diverge.
- **1D Poisson BVP analytical oracle:** $-u''(x) = \pi^2 \sin(\pi x)$ with
  $u(0) = u(1) = 0$ exhibits 2nd-order $O(h^2)$ convergence to
  $u(x) = \sin(\pi x)$.
- **Constrained KKT optimality:** Augmented Lagrangian solutions on equality
  and inequality constrained quadratics match analytical KKT optima within
  declared primal and constraint tolerances.

## `science.interval`

- **Inclusion isotonicity (Fundamental Theorem of Interval Arithmetic):**
  if $A \subseteq A'$ and $B \subseteq B'$, then
  $\text{op}(A, B) \subseteq \text{op}(A', B')$ for $+, -, \times, /, x^2, \sqrt{x}$.
- **Exact-rational oracle enclosure:** for all sampled point/interval pairs
  (including adversarial rounding boundaries, cancellation, and subnormals),
  outward-rounded results strictly enclose the exact real value computed in
  exact widened arithmetic (`lo <= exact <= hi`).
- **Algebraic identities:** `neg(neg(a)) == a`, `add(a, b) == add(b, a)`,
  `mul(a, b) == mul(b, a)`, `square(a) ⊆ mul(a, a)`, `intersect(a, b) ⊆ a`,
  `a ⊆ hull(a, b)`, and `empty()` propagates as absorbing empty element.
- **Uncertainty honesty:** `Uncertainty` with `.quadrature_rss` or
  `.linear_first_order` always rejects `to_interval()` and reports
  `is_enclosing() == false`.

## `science.graph`

- **Small-graph exact oracle (Floyd-Warshall / Dijkstra / exhaustive BFS):** on
  generated small directed and undirected graphs (including zero-weight cycles,
  parallel multi-edges, self-loops, and unreachable targets), Dijkstra
  (non-negative weights), 0-1 BFS (`W <= 1`), Dial's circular buckets
  (`W = 0, 1, 16, 64`), Bellman-Ford (including negative weights), and DAG DP
  agree identically with independent reference oracles on reachability and
  shortest-path cost.
- **Direction-optimizing BFS oracle (Beamer DO vs top-down BFS):** across
  undirected and directed RMAT power-law, Erdos-Renyi, small-world, high-diameter
  2D grid, and disconnected multi-component graphs with varying `(alpha, beta)`,
  `bfs_distances_direction_optimizing_into` and
  `bfs_distances_direction_optimizing_with_reverse_into` produce 100% identical
  distance arrays against `bfs_distances_into`, and
  `.bfs_direction_optimizing` shortest paths match `.bfs_unweighted` reachability
  and exact hop cost with validated graph edges at every step.
- **Path validity:** every reachable `Path` starts at `source`, ends at
  `target`, traverses existing graph edges, and has `total_cost` equal to the
  sum of traversed edge weights.
- **Topological order invariant:** for every edge $(u, v)$ in a DAG,
  $\text{pos}(u) < \text{pos}(v)$ in the returned `TopoOrder`.
- **Component partition & SCC condensation:** components partition
  $0..V-1$ with no overlaps or gaps; every Tarjan SCC has mutual reachability
  between all members.
- **Bipartite matching optimality:** returned matching is valid (vertex-disjoint
  edges present in the graph) and its cardinality equals an independent
  augmenting-path / König vertex-cover check on small bipartite graphs.

## `science.experiments`

- **Deterministic reproducibility:** identical `ExperimentSpec` inputs run
  twice produce bit-identical metric summaries, artifact digests, and
  `repro_digest`, regardless of wall-clock timestamps.
- **Parameter order invariance:** inserting the same parameters in any order
  produces the exact same `spec_digest`.
- **Derived PRNG stream distinctness:** `Seed.derive(t1, r1)` and
  `Seed.derive(t2, r2)` for distinct `(t, r)` pairs yield distinct deterministic
  derived seeds and streams; sweep replicate seeds derive from canonical tuple
  index so shuffling preserves per-tuple results.
- **Sweep completeness & permutation law:** `.lexicographic` and
  `.shuffled_deterministic` visit the exact same multiset of parameter tuples
  with identical per-tuple metrics and deterministic ordering per seed.
- **Statistical honesty:** `n == 1` reports `.unavailable_single_sample` with
  `stddev() == none` and `sem() == none`; `n >= 2` matches an independent
  two-pass mean/variance/SEM calculation.
