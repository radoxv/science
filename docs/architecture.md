# Architecture and Import DAG

`radoxv/science` occupies Phase 07 of the V6 ecosystem DAG and provides five
cohesive scientific computing surfaces under a lean root module (`science.v`):

```text
science (root: version, error range constants)
├── science.interval    ──► base.errors, kernels, math
├── science.sparse      ──► base.{errors,resources}, memory, collections{.search},
│                           kernels{.numeric}, tensor, linalg, math
├── science.graph       ──► base.{context,errors,resources}, memory,
│                           collections.{bitset,queue,search}, kernels, math, sync.stdatomic
├── science.solvers     ──► science.sparse, base.{context,errors,resources}, memory,
│                           kernels{.numeric}, tensor, linalg{.optimize}, math
└── science.experiments ──► base.{clock,context,errors,resources},
                            kernels.{numeric,random}, inspect{.artifacts},
                            observe{.meters}, math
```

## Acyclic Dependency Discipline

- **Internal edges:** the sole internal dependency is
  `science.solvers -> science.sparse`. All other submodules are siblings with
  zero cross-imports, keeping compile graphs minimal and preventing hidden
  semantic conflation (for example, `science.interval`'s deterministic
  enclosure `Uncertainty` is kept independent of `science.experiments`'s
  statistical replicate uncertainty).
- **Allowed runtime dependencies:** exclusively `radoxv/collections`,
  `radoxv/inspect`, `radoxv/kernels`, `radoxv/linalg`, and `radoxv/observe`
  (plus lower transitive layers `base`, `memory`, `tensor`, and audited `vlib`
  modules `math` and `sync.stdatomic`).
- **Forbidden production imports:** `drift_v`, `vlib/log`, `os`, and all
  lateral or higher-layer ecosystem repositories are rejected by
  `python3 tools/check_imports.py`.
- **No global domain state or mandatory runtime:** every solver, integrator,
  graph, frontier, preconditioner, and experiment runner takes explicit inputs,
  contexts (`base.context as bctx`), clocks (`observe.ClockRef`), and budgets
  (`base.resources.Budget`). The sole process-local atomic state is a monotonic
  `u64` counter (`sync.stdatomic`) in `science.graph` issuing fresh non-reused
  `graph_id` values per `GraphBuilder.build()` call within a process (unique
  within a single OS process lifetime, not across processes or serialization).

## Error Code Partition (`230000..232999`)

All errors use `base.errors.new_literal(...)` with stable numeric codes in the
disjoint registry block assigned to `radoxv/science`:

| Module | Range |
| --- | --- |
| `science` (root reserved) | `230000..230499` |
| `science.sparse` | `230500..230999` |
| `science.solvers` | `231000..231499` |
| `science.interval` | `231500..231999` |
| `science.graph` | `232000..232499` |
| `science.experiments` | `232500..232999` |

## Progressive Dogfooding

| Lower-layer primitive | Reused by | Avoids duplicating |
| --- | --- | --- |
| `base.errors` (`new_literal`, `destroy_error`) | All 5 submodules | Ad-hoc error strings and `-gc none` error leaks |
| `base.context as bctx` (`Context`) | `solvers`, `graph`, `experiments` | Custom cancellation flags or wall-clock deadlines |
| `base.resources.Budget` | `sparse`, `solvers`, `graph`, `experiments` | Unbounded heap growth |
| `memory.Buffer[T]`, `memory.AliasPolicy`, `checked_mul_u64` | `sparse`, `solvers`, `graph` | Raw pointer buffers and unchecked byte products |
| `collections.queue.Ring`, `collections.bitset.BitSet`, `collections.search` | `graph`, `sparse` | Custom ring queues, bit arrays, and binary searches |
| `kernels.numeric` (`Accumulator`, `dot_compensated`, `norm_l2`, `mean`, `variance`) | `sparse`, `solvers`, `experiments` | Uncompensated sums and overflow-prone norms |
| `kernels.random` (`Seed`, `Algorithm`, `Rng`) | `experiments` | Unversioned PRNG engines |
| `tensor.Tensor[f64]` / `linalg.{lu,solve,NormKind,optimize}` | `sparse`, `solvers` | Dense matrices, LU factorizations, and box-constrained inner solvers |
| `inspect.{Digest,sha256_bytes,ToolchainPin}`, `inspect.artifacts.ArtifactRef` | `experiments` | Custom SHA-256 and toolchain/artifact descriptors |
| `observe.ClockRef`, `observe.meters.MeterRegistry` | `experiments` | Global clocks and unbounded metric maps |
