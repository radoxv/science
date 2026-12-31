# Changelog

All notable changes to `radoxv/science` are documented in this file.

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 45% line coverage in each executable library source file.

- Split shortest-path dispatch and Bellman-Ford certification into private helpers without changing results or relaxation accounting.

## 0.3.2

- Reduce heap staging in sparse kernels without weakening error atomicity, and exercise concurrent reads of a shared graph under ThreadSanitizer.

- Add zero-alloc additive BFS variants on `CsrGraph` (`science/graph/structure.v`)
  while keeping `bfs_distances_into` intact:
  - `bfs_distances_into_with_scratch(ctx, source, mut frontier, mut scratch, mut dst) !int`:
    zero heap allocations on valid succeeding calls (error returns allocate
    `IError`), rejects overlapping `scratch`/`dst` with `err_invalid_policy`,
    preserves error atomicity on `dst`, and clears `frontier` on every
    traversal error exit (including mid-traversal cancellation/deadline).
  - `bfs_distances_in_place(ctx, source, mut frontier, mut dst) !int`:
    zero heap allocations on valid succeeding calls (error returns allocate
    `IError`), explicitly documented non-atomic on `dst` once validation
    succeeds (intended for private caller-owned scratch buffers), and clears
    `frontier` on every traversal error exit.
  - Add unit, error-atomicity, bidirectional partial-overlap + adjacent-slice,
    mid-traversal deadline cancellation, and LSan regression tests in
    `graph/graph_test.v`.

## 0.3.1
- Harden `science.sparse` compressed-pointer and norm workspace bounds
  (`new_csr`, `new_csc`, `new_csr_from_dense`, `Csr.transpose`, `Csr.to_csc`,
  `Csc.to_csr`, `Coo.to_csr`, `Coo.to_csc`, `SparseBuilder.build_csr`,
  `SparseBuilder.build_csc`, `SellMatrix.to_csr`, `Csr.norm(.l1)`) against
  `max_int + 1` and byte-capacity overflows (`err_overflow`), and destroy
  intercepted `IError` values in `SellMatrix` checked-arithmetic and `Coo`
  helper `or` paths under `-gc none`.
- Harden `science.solvers` numerical edge cases and convergence soundness:
  - `solvers/ode.v`: max-scaled RMS error norm in RK45 (eliminating spurious
    `.non_finite` when `ratio^2` overflows), strict subnormal step-rejection
    progress in RK45, exact constant-stage `h*k` shortcut + two-tier Shewchuk +
    double-double FMA `/6` + exact overflow-midpoint decidability in RK4,
    non-finite intermediate stage guards before invoking user `rhs` under
    `.reject`, quadratic workspace byte-capacity checks, and exact
    FMA+Shewchuk compensated residual certification in Implicit Euler (with
    scalar `n == 1` continuous-RHS IVT sign-bracketed root certification within
    `tol`, FD-collapse rejection, and per-column/post-eval cooperative
    cancellation). **Behavior tightening (for owner review):** coupled `n > 1`
    Implicit Euler steps now fail closed with `.breakdown` instead of returning
    an uncertified `.converged` whenever `tol` lies below the float64 residual
    quantization floor (onset $h \cdot \lambda \gtrsim 3 \times 10^8$ at
    `tol = 1e-8`, $||y|| \sim 1$; loosen `tol` above
    $h \cdot ||J|| \cdot \varepsilon \cdot ||y||$ or reduce `h`).
  - `solvers/linear.v`: classify CG `rz_new` and `p^T A p <= 0` exits via exact
    exponent-banded FMA triple-product Shewchuk sign certification (classifying
    rounding/underflow cancellation on SPD matrices as `.breakdown` and true
    non-positive curvature as `.not_spd`), verify strict true residual at GMRES
    restart entry in `.approx` mode (counting extra SpMVs in `evaluations`),
    support subnormal Arnoldi normalization, check quadratic GMRES workspace
    byte capacity, separate `.non_finite` from `.breakdown` in BiCGSTAB/GMRES
    under `.propagate`, and destroy intercepted `IError` values in scaling
    fallbacks.
  - `solvers/bvp.v`: check `2 * inv_h2` diagonal overflow and workspace byte
    capacity (`err_overflow`), and use magnitude-ordered opposite-sign TwoSum
    compensated summation when both Dirichlet boundaries contribute to a single
    interior node.
  - `solvers/constrained.v`: use FMA-backed scale-aware factored Augmented
    Lagrangian penalty evaluation and FMA multiplier updates, check Jacobian
    workspace byte capacity, propagate non-finite Lagrangian gradients in
    `kkt_proj_grad_norm`, and enforce KKT complementary slackness for inequality
    constraints.
- Harden `science.graph`: check node/edge staging workspace byte capacity before
  `next_graph_id()` and `GraphBuilder.build()` allocations (`err_overflow`),
  enforce strict weak ordering for `NaN` edge weights in `compare_edges`, reject
  reachable non-finite weights across overflow-routing fallback paths, certify
  exact Bellman-Ford shortest-path optimality and correctly rounded (Boldo-
  Melquiond) IEEE-754 final path costs across both nonnegative and
  negative-weight graphs via fresh predecessor-tree error bounds, local exact
  tree certification (including `> 1e307` exact edges without extra
  relaxations), and warm-started FIFO SPFA exact repair within the shared
  `max_relaxations` budget (note: non-integer decimal graphs with rounding-level
  path improvements may charge incremental repair relaxations against
  `max_relaxations`), and destroy intercepted `IError` values in
  `checked_mul_u64` error paths.
- Harden `science.experiments`: propagate `NaN` order-invariantly in
  `MetricSummary` extrema under `.propagate`, count every started replicate
  callback in `replicates_attempted()`, honor cancellation/deadline precedence
  across final replicates, aggregate-limit hits, and callback cancellation
  without clobbering provenance, preserve first-replicate failure metadata when
  `code == 0`, validate foreign registry handles atomically in
  `new_experiment_meters_from_handles`, and register the histogram first in
  `new_experiment_meters`.

## 0.3.0

- Add additive `SELL-C-sigma` sparse matrix format (`SellMatrix`, `SellConfig`,
  `strict_sell_config`, `max_sell_slice_height = 64`, `new_sell_from_csr`) to
  `science.sparse` (`sparse/sell.v`), leaving `Csr` completely unchanged:
  - Packs slices of `C` rows column-major with compact 32-bit `i32` column
    indices and optional local descending row-length sorting across windows of
    `sigma` rows (`sigma == 1` omits permutation buffers).
  - Preserves ascending intra-row column order and skips all padding slots
    (never computing `0.0 * x` on padded lanes), delivering bit-exact
    `mul_vec_into` / `mul_vec` / `mul_trans_vec_into` parity against `Csr`
    across both `.strict` and `.approx` modes and `.reject` / `.propagate` NaN
    policies, plus `get`, `to_csr`, `padding_ratio`, `stored_slots`,
    `size_bytes`, and idempotent `-gc none` `destroy()`.
- Add Beamer direction-optimizing BFS and reusable incoming-adjacency indexing
  to `science.graph` (`graph/bfs_do.v`, `graph/paths.v`):
  - `BfsDirectionConfig` (`validate()`, `strict_direction_optimizing_bfs_config()`),
    `BfsReport`, and graph-scoped `ReverseIndex` (`CsrGraph.build_reverse_index`,
    `in_degree`, idempotent `destroy()`, fail-closed cross-graph validation).
  - All-vertices `CsrGraph.bfs_distances_direction_optimizing_into` and
    `CsrGraph.bfs_distances_direction_optimizing_with_reverse_into` with
    overflow-free Beamer switching (`m_f > m_u / alpha` on strictly growing
    frontiers, `n_f * beta < n` on non-growing frontiers), lazy bitmap and
    directed reverse-index allocation (zero extra overhead on high-diameter
    grids and undirected graphs), error-atomic `dst` staging, cooperative `ctx`
    cancellation, and strict `max_relaxations` enforcement across both
    top-down and bottom-up phases.
  - Single-pair `ShortestPathAlgorithm.bfs_direction_optimizing`
    (`strict_bfs_direction_optimizing_config()`,
    `strict_bfs_direction_optimizing_config_with(...)`, and
    `CsrGraph.shortest_path_with_reverse`) with target-first bottom-up probing
    and deterministic minimum-index bottom-up predecessor policy.
- Add differential oracle law suites (`SellMatrix` bit-exact parity vs `Csr`;
  direction-optimizing BFS distance & path parity vs top-down BFS across RMAT,
  Erdos-Renyi, small-world, 2D grid, and disconnected graphs) and extend
  `.drift/contracts/science-sparse.toml` (+3 cases) and
  `.drift/contracts/science-graph.toml` (+3 cases) to 5 contracts / 65 cases.

## 0.2.0

- Add small-integer shortest-path solvers to `science.graph`:
  - `ShortestPathAlgorithm.zero_one_bfs` (`strict_zero_one_bfs_config()`):
    `O(V + E)` 0-1 BFS backed by a fixed preallocated circular deque (`2 * V`
    capacity) supporting repeated back-then-front relaxations, zero-weight
    cycles, and parallel edges.
  - `ShortestPathAlgorithm.dial_buckets` (`strict_dial_config(max_weight)`):
    Dial's algorithm with `W + 1` intrusive circular doubly-linked buckets
    (worst-case `O(E + V * (W + 1))` — classically `O(E + V * W)` for `W >= 1`
    — time, `O(V + W)` space) with explicit `ShortestPathConfig.max_weight ?int`
    and hard ceiling `max_dial_bucket_weight` (`65536`).
  - Add `err_invalid_weight` (`232021`) and fail-closed validation rejecting
    negative, non-finite, non-integer, and out-of-range weights, plus a
    defence-in-depth checked distance guard at the exact `f64` ceiling (`2^53`).
- Upgrade `science.sparse` `COO -> CSR` and `COO -> CSC` normalization
  (`Coo.to_csr`, `Coo.to_csc`, `SparseBuilder.build_csr`,
  `SparseBuilder.build_csc`) and `Coo.has_duplicates` from global
  `O(nnz log nnz)` sorting to degree counting, prefix sum, insertion-order
  scatter, and per-row/column stable sorting (`O(rows + nnz + sum(d_i log d_i))`
  for CSR, `O(cols + nnz + sum(d_j log d_j))` for CSC), preserving bit-exact
  duplicate aggregation (`.sum`, `.replace`, `.reject`), post-aggregation
  `zero_drop`, `-0.0` handling, `NaN`/`Inf` rejection, and error atomicity.
- Add differential oracle law suites (0-1 BFS and Dial against Dijkstra; COO
  normalization against an independent reference normalizer) and extend
  `.drift/contracts/science-graph.toml` (5 contracts / 59 cases).
- Update CI `v_deps` pins, enable `attach_drift_evidence: true` in
  `.github/workflows/release.yml`, and exclude `.drift/` from source release
  tarballs in `tools/package.sh`.

## 0.1.1

- Fix `science.interval` finite overflow detection on mixed finite/infinite
  intervals by replacing the global `was_inf` shortcut with per-endpoint
  overflow propagation from scalar EFT primitives across `add`, `sub`, `mul`,
  `div_split` (with and without zero), `square`, `pow_int`/`pow_uint`, and
  `from_mid_rad`.
- Ensure positive lower-endpoint overflow (where `add_down(max_f64, max_f64)`
  saturates finitely) and negative upper-endpoint overflow are detected and
  return `err_overflow` (`231506`) under `OverflowPolicy.reject` across
  `.outward`, `.nearest`, and `.inward` rounding modes (never
  `err_invalid_bounds` `231503`), and saturate cleanly without degenerate
  `[+Inf, +Inf]` / `[-Inf, -Inf]` bounds under `OverflowPolicy.saturate_inf`.
- Upgrade `pow_int` to normalized 106-bit double-double exponentiation and
  direct sign-aware negative-power evaluation (eliminating spurious near-`max_f64`
  and intermediate reciprocal overflows, inward empty-interval resurrection, and
  `[0, 0]^-k` `.empty_domain` status loss), and merge touching/overlapping rays
  in `div_split` to preserve disjointness.
- Document overflow semantics in `docs/modules/interval.md`, add unit and law
  regression tests, and align shared CI/release workflow and dependency pins to
  `radoxv/.github` `v1.0.4`.

## 0.1.0

- Add `science.sparse`: `Csr`, `Csc`, `Coo`, bounded `SparseBuilder` with
  explicit duplicate and zero-drop policies, `mul_vec_into`/`mul_vec`/
  `mul_trans_vec_into`, dense `tensor.Tensor[f64]` conversion, sparse matrix
  norms, and `Preconditioner` (Identity, Jacobi, SSOR, ILU(0)).
- Add `science.solvers`: `Tolerance`, `SolveReport`, iterative sparse
  `LinearSolver` (CG, BiCGSTAB, restarted GMRES(m)), `OdeProblem` and
  `Integrator` (RK4, adaptive Dormand-Prince RK45, implicit Backward Euler via
  `linalg.lu`), 1D Dirichlet Poisson BVP assembly/solve, and Augmented
  Lagrangian constrained optimization built on `linalg.optimize`.
- Add `science.interval`: pure-value `Interval`, `RoundingMode` (verified
  software EFT outward rounding without global FPU rounding mutation), `Bound`
  with explicit overflow and division-by-zero policies (including two-part
  extended division), interval Newton contraction, and deterministic
  `Uncertainty` separated from probabilistic error models.
- Add `science.graph`: compressed `CsrGraph` with graph-scoped `NodeId`,
  `Edge`, `Topology` snapshot, bounded `Frontier` (`collections.queue.Ring` +
  `collections.bitset.BitSet`), `Path` (BFS, Dijkstra, Bellman-Ford with
  negative-cycle detection, DAG DP), Kahn topological sort, connected and
  Tarjan SCC components, and Hopcroft-Karp bipartite matching.
- Add `science.experiments`: content-addressed `ExperimentSpec`, versioned
  deterministic `Seed` (`kernels.random`), `Artifact` / `ArtifactView`
  (`inspect.Digest` + origin + `inspect.artifacts.ArtifactRef` interop),
  bounded `ParameterSweep`, `RunReport` with Welford metric summaries and
  wall-clock-invariant lineage digests, and optional `observe.meters` telemetry.
- Add DRIFT behaviour contracts (5 contracts / 55 cases), law/oracle test
  suites, runnable examples, `-gc none` ASan/LSan/UBSan verification, and
  shared Linux/Windows CI and tagged SLSA release workflows.

## [Unreleased]


- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).
- **CI (`v_deps`):** sync pinned dependency refs to v0.2.2 (storage), v0.4.2 (bench), v0.4.0 (inspect).
