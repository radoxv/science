# Changelog

All notable changes to `radoxv/science` are documented in this file.

## [Unreleased]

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
