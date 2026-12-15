# API Design Standard

`radoxv/science` implements V6 Design Standard 0.2 consistently with
`radoxv/base`, `radoxv/memory`, `radoxv/collections`, `radoxv/kernels`,
`radoxv/tensor`, `radoxv/linalg`, `radoxv/observe`, and `radoxv/inspect`.

## Core Principles

1. **Native first:** use V's `?T`, `!T`, `IError`, `[]T`, and concrete structs.
   No custom `Result[T]` wrappers, global singletons, or universal solver
   supertypes.
2. **Progressive dogfooding:** reuse lower-layer types directly instead of
   duplicating them: `base.errors`, `import base.context as bctx`,
   `base.clock`, `base.resources.Budget`, `memory.{Buffer,AliasPolicy}`,
   `collections.{queue.Ring,bitset.BitSet,search.SortedView}`,
   `kernels.{FpMode,NanPolicy,numeric,random}`, `tensor.Tensor[f64]`,
   `linalg.{NormKind,lu,solve,optimize}`, `observe.{ClockRef,meters}`, and
   `inspect.{Digest,sha256_bytes,ToolchainPin,artifacts.ArtifactRef}`.
3. **Mechanism separated from policy:** every mode, policy, or status enum
   defines `.unset` as its first value (`0`) and fails closed. Every plain
   input `*Config`, `*Limits`, `*Policy`, or `*Problem` struct (such as
   `Poisson1dProblem`) exposes `pub fn (c XConfig) validate() !` and rejects
   zero values; opaque owning types (`OdeProblem`, `ConstrainedProblem`,
   `Csr`, `CsrGraph`, `ExperimentSpec`) validate at construction and expose
   `is_valid() bool`. Named presets (`strict_*_config`, `strict_outward_policy`,
   etc.) document all chosen constants explicitly without hidden defaults.
4. **Canonical `*_into` signature ordering:** every free or matrix `*_into`
   function uses `(inputs..., mut dst, policy/limits...)` with canonical
   destination name `dst`. On `copy_*_into` and `to_*_into` methods, `mut dst`
   immediately follows the receiver (`copy_row_into(mut dst_cols, mut dst_vals, row)`,
   `copy_neighbors_into(mut dst, node)`, `copy_state_at_into(mut dst, index)`).
5. **Cancellation channels (explicit per module):**
   - `science.solvers` returns `Ok` with `SolveStatus.canceled` / `.deadline_exceeded`
     without mutating `dst`.
   - `science.graph` returns `err_canceled` (`232016`, `.canceled`) /
     `err_deadline_exceeded` (`232017`, `.timeout`).
   - `science.experiments` records `RunStatus.canceled` / `.deadline_exceeded`
     inside `RunReport` / `SweepReport` so partial provenance and timing stay
     observable.
5. **No boolean validity input fields:** public input structs never expose
   `pub: valid bool` or `pub: initialized bool`; validity is queried via
   `is_valid() bool` or checked via `validate() !`.
6. **Docstrings on all public declarations:** every `pub struct`, `pub enum`,
   `pub type`, `pub const`, and `pub fn` carries a concise docstring declaring
   applicable preconditions, ownership, cost, and failure semantics.
7. **Status vs payload separation:** iterative solvers, ODE integrators,
   graph traversals, and experiments carry explicit status enums (`SolveStatus`,
   `EnclosureStatus`, `RunStatus`, `reachable`) and fail closed when callers
   request payloads unavailable for the reported status.
8. **Error atomicity:** every mutating method and `*_into` function validates
   all inputs, shapes, policies, aliasing, and finiteness before modifying live
   state or `dst`.

## Disjoint Stable Error Codes (`230000..232999`)

All errors use `base.errors.new_literal(code, category, msg)` so callers branch
on `errors.code_of(err)` or `errors.category_of(err)`, never message text.
Lower-layer errors are translated into the owning module's code range and torn
down with `base.errors.destroy_error(err)` so `-gc none` builds leak 0 bytes.

| Module | Code range | Summary |
| --- | --- | --- |
| `science` | `230000..230499` | Root reserved range |
| `science.sparse` | `230500..230999` | `230501..230514` (policy, uninitialized, shape, OOB, structure, duplicate, NaN/Inf, mismatch, overlap, singular pivot, limit, overflow, alloc, device) |
| `science.solvers` | `231000..231499` | `231001..231014` (policy, uninitialized, problem, tolerance, shape, NaN/Inf, overlap, nil callback, callback failed, no solution, limit, overflow, alloc, singular) |
| `science.interval` | `231500..231999` | `231501..231509` (policy, uninitialized, bounds, empty, div-by-zero, overflow, domain, method mismatch, length mismatch) |
| `science.graph` | `232000..232499` | `232001..232021` (policy, uninitialized, invalid node, cross-graph node, edge, duplicate, self-loop, negative weight, negative cycle, cycle, directed required, not bipartite, unreachable, limit, overflow, canceled, deadline, NaN/Inf, alloc, undirected required, invalid weight) |
| `science.experiments` | `232500..232999` | `232501..232514` (policy, uninitialized, spec, seed, param, duplicate param, artifact, sweep, limit, overflow, NaN/Inf, nil callback, OOB, alloc) |

## API Review Checklist

- [ ] Every public verb matches Design Standard 0.2 (`new_*`, `*_into`,
      `copy_*_into`, `validate`, `clear`, `destroy`).
- [ ] Every `pub struct`, `pub enum`, `pub type`, and `pub fn` has a docstring.
- [ ] Zero-value structs, `.unset` policies, and cross-instance handles fail closed.
- [ ] Mutating operations preserve error atomicity on every rejection path.
- [ ] Negative cases, independent reference oracles, and DRIFT contracts cover
      all promised invariants.
