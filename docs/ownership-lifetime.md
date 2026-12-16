# Ownership, Lifetime, and `-gc none` Safety

`radoxv/science` supports both V's default garbage collector and manual memory
management (`-gc none`). Every test binary and runnable example is verified
under `-gc none` with GCC ASan/LSan/UBSan (`make lsan`) for zero leaks and zero
undefined behaviour.

## Value Types vs Owning Types

- **Pure value types (0 heap allocations, no `destroy()`):**
  - `science.interval`: `Interval`, `Bound`, `Uncertainty`, `IntervalPolicy`,
    and all rounding/arithmetic helpers.
  - `science.sparse`: `Triplet`, `BuilderConfig`, `SpMvConfig`, `SellConfig`,
    `PreconditionerConfig`.
  - `science.solvers`: `Tolerance`, `SolveReport`, `LinearSolveConfig`,
    `IntegratorConfig`, `ConstrainedConfig`, `Poisson1dProblem`.
  - `science.graph`: `NodeId`, `Edge`, `Topology`, `GraphBuilderConfig`,
    `BfsDirectionConfig`, `BfsReport`, `ShortestPathConfig`.
  - `science.experiments`: `Seed`, `SweepLimits`, `MetricSummary`.
- **Single-owner heap types (idempotent `destroy()` required under `-gc none`):**
  - `science.sparse`: `Coo`, `Csr`, `Csc`, `SellMatrix`, `SparseBuilder`, `Preconditioner`.
  - `science.solvers`: `OdeProblem`, `OdeSolution`, `ConstrainedProblem`,
    `ConstrainedSolution`, `Poisson1dSolution`.
  - `science.graph`: `GraphBuilder`, `CsrGraph`, `ReverseIndex`, `Frontier`, `Path`,
    `TopoOrder`, `Components`, `Matching`.
  - `science.experiments`: `ExperimentSpec`, `Artifact`, `ParameterSweep`,
    `TrialInput`, `TrialOutput`, `RunReport`, `SweepReport`, `ExperimentMeters`.
  - Non-owning views (no `destroy()`): `experiments.ArtifactView`.

## Lifetime Invariants

1. **Idempotent `destroy()`:** calling `destroy()` multiple times on an owning
   value, on a partially initialized value during error rollback, or on a
   zero-initialized value is a safe no-op. Every `destroy()` frees owned
   backing storage and owned strings, zeroes internal lengths, pointers, and
   flags, and clears `initialized = false`.
2. **No silent double ownership:** do not shallow-copy an owning struct and
   call `destroy()` on both copies. When transferring `Artifact` or `RunReport`
   ownership from `TrialOutput` to `RunReport` or from `RunReport` to
   `SweepReport`, the source slot is cleared (`Artifact{}` / `RunReport{}`)
   immediately so only the destination destroys the moved allocations.
3. **Callback `user_data` lifetime:** callers passing callbacks (`OdeRhsFn`,
   `Poisson1dRhsFn`, `ConstrainedEvalFn`, `TrialFn`) own the memory referenced
   by `user_data` and must keep it alive for the full duration of the solve or
   experiment run.
4. **Error teardown under `-gc none`:** all library errors are created with
   `base.errors.new_literal(...)` (static literal messages, zero heap string
   allocations). Callers catching errors must tear them down with
   `errors.destroy_error(err)`.
5. **Error atomicity:** every mutating method and `*_into` function validates
   all inputs, shapes, policies, aliasing, and numeric finiteness—staging
   intermediate results when needed—before committing writes to `self` or
   `dst`. On error return, `self` and `dst` remain bit-for-bit unchanged.
6. **Alias enforcement:** `*_into` functions taking `memory.AliasPolicy` check
   overlapping slices via `memory.slices_overlap`; under `.forbid_overlap`
   (the strict preset), overlapping `x` and `dst` fail closed with
   `err_overlap_denied` without mutating `dst`.
7. **External references:** `observe.ClockRef` (when backed by a
   `clock.ManualClock`) and `observe.meters.MeterRegistry` handles must outlive
   the `ExperimentSpec` or `ExperimentMeters` instances that reference them.
   `ExperimentMeters.destroy()` drops its cloned registry handle without
   closing the caller's registry.
8. **Concurrency:** value types are trivially safe to share by value across
   threads. Immutable built structures (`Csr`, `Csc`, `CsrGraph`,
   `Preconditioner`, `ExperimentSpec`) are safe for concurrent read-only
   access once constructed, provided callers pass independent mutable output
   buffers (`dst`) and independent `Frontier` or `kernels.random.Rng` states.
   Mutable builders, frontiers, and solutions are single-owner and not
   internally synchronized.
