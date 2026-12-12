# science

[![CI](https://github.com/radoxv/science/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/science/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Explicit-policy scientific computing for **V**: sparse matrices and
preconditioners, ODE/PDE and iterative/constrained solvers, verified
outward-rounded interval arithmetic, compressed graphs, and reproducible
experiments with parameter sweeps and lineage.

- **Separate mechanism from policy:** duplicate aggregation, zero-drop
  thresholds, floating-point evaluation (`kernels.FpMode`), NaN handling
  (`kernels.NanPolicy`), view aliasing (`memory.AliasPolicy`), preconditioner
  pivots, solver tolerances, interval rounding and division-by-zero handling,
  uncertainty combination methods, graph directedness/weights, sweep ordering,
  and failure policies are always explicit. Unset enums and zero-value structs
  fail closed.
- **Progressive ecosystem dogfooding (Phase 07 acyclic DAG):** built directly
  on lower ecosystem layers without duplicating buffers, views, tensors, dense
  factorizations, bounded rings/bitsets, compensated reductions, deterministic
  PRNGs, clocks, bounded metrics, or SHA-256 digests. Allowed runtime
  dependencies are strictly
  [`radoxv/collections`](https://github.com/radoxv/collections),
  [`radoxv/inspect`](https://github.com/radoxv/inspect),
  [`radoxv/kernels`](https://github.com/radoxv/kernels),
  [`radoxv/linalg`](https://github.com/radoxv/linalg), and
  [`radoxv/observe`](https://github.com/radoxv/observe) (plus lower layers
  `base`, `memory`, `tensor`, and transitive packages declared in CI).
- **Default GC and `-gc none`:** every owning matrix, builder, preconditioner,
  solution, graph, frontier, path, spec, sweep, and experiment result exposes
  an idempotent `destroy()`, verified for zero leaks under ASan/LSan/UBSan via
  `make lsan`.

## Installation

Add `science` and its ecosystem dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/science',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/inspect',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/linalg',
		'https://github.com/radoxv/observe',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Assemble a sparse SPD matrix, solve it with Conjugate Gradient, compute an
outward-rounded interval product, find a shortest path on a compressed directed
graph, and run a deterministic seeded experiment with lineage digest.

```v
module main

import base.clock
import base.context as bctx
import base.errors
import inspect
import kernels.random
import observe
import science.experiments
import science.graph
import science.interval
import science.solvers
import science.sparse

fn trial_fn(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	mut rng := input.seed.new_rng()!
	val := rng.next_f64_unit()!
	out.record_metric('energy', val)!
}

fn run() ! {
	mut sb := sparse.new_sparse_builder(sparse.strict_builder_config(2, 2, 4)!)!
	defer {
		sb.destroy()
	}
	sb.add(0, 0, 4.0)!
	sb.add(0, 1, 1.0)!
	sb.add(1, 0, 1.0)!
	sb.add(1, 1, 3.0)!
	mut a := sb.build_csr()!
	defer {
		a.destroy()
	}
	rhs := [1.0, 2.0]
	defer {
		unsafe { rhs.free() }
	}
	mut x := [0.0, 0.0]
	defer {
		unsafe { x.free() }
	}
	ctx := bctx.background()
	lcfg := solvers.strict_cg_config(64, solvers.Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	})!
	rep := solvers.solve_linear_into(&ctx, &a, rhs, mut x, lcfg)!
	assert rep.status == .converged

	iv_a := interval.new(1.0, 2.0)!
	iv_b := interval.new(3.0, 4.0)!
	bnd := interval.mul(iv_a, iv_b, interval.strict_outward_policy())!
	assert bnd.is_enclosure_guaranteed()

	mut gb := graph.new_graph_builder(graph.strict_directed_builder_config(3, 4)!)!
	defer {
		gb.destroy()
	}
	gb.add_edge(0, 1, 1.5)!
	gb.add_edge(1, 2, 2.5)!
	mut g := gb.build()!
	defer {
		g.destroy()
	}
	src := g.node(0)!
	dst := g.node(2)!
	mut path := g.shortest_path(&ctx, src, dst, graph.strict_dijkstra_config())!
	defer {
		path.destroy()
	}
	assert path.is_reachable()

	wall := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(wall, 1000)!
	defer {
		mc.destroy()
	}
	clk := observe.manual_clock_ref(mc)!
	payload := [u8(1), 2, 3, 4]
	defer {
		unsafe { payload.free() }
	}
	mut spec := experiments.new_experiment_spec(experiments.ExperimentConfig{
		name:                     'demo'
		protocol:                 'monte-carlo-v1'
		version:                  '0.1.0'
		env_label:                'workstation'
		toolchain:                inspect.ToolchainPin{
			v_version:   '0.5.3'
			v_commit:    'c53fad065b549fcb50406f59aeea1b1c320541af'
			c_compiler:  'gcc'
			target_os:   'linux'
			target_arch: 'x86_64'
		}
		input_digest:             inspect.sha256_bytes(payload)
		seed:                     experiments.new_seed(random.seed_from_u64(42), .pcg32_v1)!
		replicates:               3
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
	})!
	defer {
		spec.destroy()
	}
	mut res := experiments.run(&ctx, &spec, trial_fn, unsafe { nil })!
	defer {
		res.destroy()
	}
	assert res.status() == .succeeded
	assert res.repro_digest().is_valid()
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('science quick start failed')
		exit(1)
	}
}
```

See the runnable examples in [`examples/basic/`](examples/basic/) (sparse CSR/CSC,
preconditioned CG, interval enclosures, graph shortest paths),
[`examples/solvers/`](examples/solvers/) (RK45 adaptive ODE, stiff implicit
Euler, 1D Poisson BVP, constrained Augmented Lagrangian optimization), and
[`examples/experiments/`](examples/experiments/) (reproducible parameter sweep,
artifacts, lineage digests, and `observe.meters` telemetry).

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Sparse](docs/modules/sparse.md) | `import science.sparse` | `Csr`, `Csc`, `Coo`, bounded `SparseBuilder` with explicit duplicate/zero-drop policies, `mul_vec_into`/`mul_vec`/`mul_trans_vec_into`, dense `tensor.Tensor[f64]` conversion, sparse matrix norms, and `Preconditioner` (Identity, Jacobi, SSOR, ILU(0)) |
| [Solvers](docs/modules/solvers.md) | `import science.solvers` | `Tolerance`, `SolveReport`, `LinearSolver` (CG, BiCGSTAB, restarted GMRES(m) over `science.sparse.Csr`), `OdeProblem` and `Integrator` (RK4, adaptive Dormand-Prince RK45, implicit Backward Euler via `linalg.lu`), 1D Dirichlet Poisson BVP, and Augmented Lagrangian constrained optimization via `linalg.optimize` |
| [Interval](docs/modules/interval.md) | `import science.interval` | Pure-value `Interval`, `RoundingMode` (verified IEEE-754 EFT outward rounding without global FPU state mutation), `Bound` (explicit enclosure/overflow status and division-by-zero policies including IEEE-1788 two-part split), interval Newton contraction, and deterministic `Uncertainty` (strictly separated from probabilistic models) |
| [Graph](docs/modules/graph.md) | `import science.graph` | Compressed `CsrGraph` with graph-scoped `NodeId`, `Edge`, `Topology` snapshot, bounded `Frontier` (`collections.queue.Ring` + `collections.bitset.BitSet`), `Path` (BFS, Dijkstra, Bellman-Ford with negative-cycle detection, DAG DP), Kahn topological sort, connected & Tarjan SCC components, and Hopcroft-Karp bipartite matching |
| [Experiments](docs/modules/experiments.md) | `import science.experiments` | Content-addressed `ExperimentSpec`, versioned deterministic `Seed` (`kernels.random`), `Artifact` / `ArtifactView` (`inspect.Digest` + `origin` + `inspect.artifacts.ArtifactRef` interop), bounded `ParameterSweep` (lexicographic and deterministic shuffled), `RunReport` with Welford metric uncertainty and wall-clock-invariant lineage `repro_digest`, and optional `observe.meters` instrumentation |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md) · [Changelog](CHANGELOG.md)

## Scope and Non-Guarantees

- Pure-V deterministic CPU baselines in `v0.1.0` with zero external C
  libraries (no SuiteSparse, PETSc, SUNDIALS, MPFI, or BLAS binary linkage).
- `science.interval` implements software-verified IEEE-754 binary64 outward
  rounding using Knuth `TwoSum`, `math.fma(a, b, -p)` with `2^512` scaling on
  residual underflow (`|p| < 2^-969`), residual-checked division/square-root,
  and exact bit-level `next_down`/`next_up`. Soundness requires standard
  IEEE-754 binary64 round-to-nearest-even CPU mode without FMA contraction
  (`-ffp-contract=off`), without `-ffast-math`, and without x87 80-bit double
  rounding. It never mutates thread-local FPU rounding flags (`fesetround`);
  transcendental interval functions (`sin`, `exp`, `log`) are not included in
  `v0.1.0`.
- `science.solvers` provides deterministic baseline iterative linear solvers
  (CG, BiCGSTAB, GMRES), ODE integrators (RK4, RK45, implicit Backward Euler),
  a 1D Dirichlet Poisson BVP helper, and an Augmented Lagrangian constrained
  optimization solver. Convergence is guaranteed only within declared
  tolerances, step/iteration budgets, and mathematical assumptions (e.g., SPD
  for CG, smoothness/regularity for Newton and Augmented Lagrangian); `SolveStatus`
  never conflates non-convergence, breakdown, step underflow, or cancellation
  with `.converged`.
- `science.graph` targets static CSR graphs with integer indices and `f64`
  edge weights. Dynamic online graph mutations require rebuilding via
  `GraphBuilder`. Negative weights are rejected by Dijkstra and handled
  explicitly by Bellman-Ford (failing closed on reachable negative cycles).
- `science.experiments` records deterministic provenance digests, PRNG seeds,
  metrics, artifacts, and failures in memory. Persistent artifact storage,
  distributed cluster execution, and cryptographic signing of provenance
  receipts are outside the scope of `v0.1.0`.
- V does not enforce compile-time borrow checking. Lifetime safety of callback
  `user_data`, borrowed views, and single-owner `destroy()` under `-gc none`
  are runtime contracts verified by ASan/LSan/UBSan and tests, not static
  compiler proofs.

## Verification & Development

Pinned toolchain, lint policy, dependency versions, and DRIFT metadata live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 55 cases). Install the declared `radoxv/*` dependencies in
`~/.vmodules` or check them out as siblings under the same parent directory.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, lint, DRIFT with mutants, bridge provenance
make package # reproducible source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, external consumer probes, and Linux sanitizer
and lint checks. `make lsan` compiles and runs every native test file and
example under `-gc none` with ASan/LSan/UBSan. The local DRIFT gate is
separate from ordinary CI; see [governance](docs/governance.md) and
[evidence](docs/evidence.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT License ([`LICENSE`](LICENSE)).
