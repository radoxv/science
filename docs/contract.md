# Behaviour Contracts (DRIFT)

DRIFT schema 0.3 is the sole authoritative behaviour contract for
`radoxv/science`. README and module specifications explain, and never override,
approved contracts under `.drift/contracts/`.

## Contract Perimeter (5 Contracts / 65 Cases)

All contracts use the local `.drift/profiles/science-api@1.toml` profile and
explicit `scope.indirect = "none"`:

| Contract | Surface | Cases | Bound production & test files |
| --- | --- | --- | --- |
| [`science-sparse.toml`](../.drift/contracts/science-sparse.toml) | `science.sparse` | 14 | `sparse/sparse.v`, `sparse/builder.v`, `sparse/csr.v`, `sparse/csc.v`, `sparse/sell.v`, `sparse/precond.v`, `sparse/sparse_test.v`, `sparse/sparse_laws_test.v` |
| [`science-solvers.toml`](../.drift/contracts/science-solvers.toml) | `science.solvers` | 11 | `solvers/solvers.v`, `solvers/linear.v`, `solvers/ode.v`, `solvers/bvp.v`, `solvers/constrained.v`, `sparse/sparse.v`, `sparse/builder.v`, `sparse/csr.v`, `sparse/precond.v`, `solvers/solvers_test.v`, `solvers/solvers_laws_test.v` |
| [`science-interval.toml`](../.drift/contracts/science-interval.toml) | `science.interval` | 11 | `interval/interval.v`, `interval/rounding.v`, `interval/ops.v`, `interval/uncertainty.v`, `interval/interval_test.v`, `interval/interval_laws_test.v` |
| [`science-graph.toml`](../.drift/contracts/science-graph.toml) | `science.graph` | 18 | `graph/graph.v`, `graph/frontier.v`, `graph/paths.v`, `graph/bfs_do.v`, `graph/structure.v`, `graph/matching.v`, `graph/graph_test.v`, `graph/graph_laws_test.v` |
| [`science-experiments.toml`](../.drift/contracts/science-experiments.toml) | `science.experiments` | 11 | `experiments/experiments.v`, `experiments/seed.v`, `experiments/artifact.v`, `experiments/sweep.v`, `experiments/runner.v`, `experiments/experiments_test.v`, `experiments/experiments_laws_test.v` |

## Claim Limits

- `verified` means every contract case produced fresh, conforming bridge
  observations under `tools/drift/tests/*_drift_test.v` without stubbing the
  SUT. It is scoped assurance, not universal correctness.
- `killed` measures sensitivity of the bridge suite to DRIFT contract mutants,
  not full implementation mutation coverage.
- Contract approval is strictly owner-controlled (`drift approve`). Agents
  never approve contracts or hand-edit `[approval]`, `*.jsonl`, or `*.meta.json`.
