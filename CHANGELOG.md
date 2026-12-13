# Changelog

All notable changes to `radoxv/science` are documented in this file.

## [Unreleased]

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
