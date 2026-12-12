# Agent guide

`radoxv/science` — Phase 07 V scientific computing library (compiler pin:
`.v-version` / `tools/v-commit`). Support both default GC and `-gc none`.
Allowed external runtime dependencies: strictly `radoxv/collections`,
`radoxv/inspect`, `radoxv/kernels`, `radoxv/linalg`, and `radoxv/observe`
(plus transitive lower layers `base`, `memory`, `tensor`, `tasks`, `check`,
`bench`, `codec`, `storage`, `state`).

## Read only what the change needs

1. Start with the target module (`science.v`, `sparse/`, `solvers/`,
   `interval/`, `graph/`, or `experiments/`) and nearby tests. When DRIFT is
   active, use `drift recall query` to locate the relevant seam. Do not
   bulk-read `docs/` or all contracts.
2. Public API → `docs/api-design.md` and the target module spec
   (`docs/modules/{sparse,solvers,interval,graph,experiments}.md`).
3. Manual memory (`-gc none`) or handle/callback lifetimes → `docs/ownership-lifetime.md`.
4. Covered behaviour → only the affected `.drift/contracts/<id>.toml` and the DRIFT skill.
5. V compiler or `vlib` bugs → follow the [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Hard invariants

- Keep imports strictly acyclic (`science.solvers -> science.sparse`; all other
  submodules are leaves relative to each other; never import `drift_v`,
  `vlib/log`, `os`, or lateral/higher repositories in production). Use
  canonical `import base.context as bctx` and natural module names otherwise
  (e.g. `import base.clock`, not `bclock`). Run `make check-imports`.
- Error codes strictly occupy `230000..232999` (`errors.new_literal(...)`):
  `sparse` `230500..230999`, `solvers` `231000..231499`, `interval`
  `231500..231999`, `graph` `232000..232499`, `experiments` `232500..232999`.
- Fail closed on `.unset` enum policies, zero-value structs/handles, invalid
  configs (`.validate() !`), overflow, unsorted/invalid CSR/CSC structures,
  singular pivots, non-SPD CG inputs, division by zero-containing intervals,
  non-enclosing uncertainty conversions, cross-graph `NodeId`, negative weights
  in Dijkstra, reachable negative cycles, non-bipartite matchings, and
  non-finite inputs under `.reject`. Preserve error atomicity on mutating
  operations and `*_into` destinations.
- Keep `unsafe` confined to explicit buffer/memory boundaries. Make every
  owning type's `destroy()` idempotent under `-gc none`. Set
  `V_C_ERROR_BUG_REPORT_DISABLED=1` for all V checks.
- Never weaken checks or oracles. Preserve negative cases and failing seeds;
  report missing or blocked evidence. Never fabricate observations or reuse
  stale evidence.
- Never run `drift approve` on the owner's behalf. Never edit trust roots or
  workflows without explicit owner approval.
- Update `CHANGELOG.md` under `## [Unreleased]` or use the `skip-changelog`
  label. On green code PRs, consider a
  [Countergreen](https://github.com/rad-ox/countergreen) test-adequacy review
  before merge and an [Assertide](https://github.com/rad-ox/assertide)
  evidence-bound check on completion/release handoffs.

## Verify

- `make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`,
  `make vet`, `make test`, `make lsan`, `make lint`, `make drift-check`,
  `make drift-gate`, `make bridge-provenance`; `make check` runs all together.
- Start with checks closest to the change; report exactly what passed, failed,
  or was not run.
