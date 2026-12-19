# science

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/science/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/science/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Scientific computing for V: sparse matrices and preconditioners, iterative
linear/ODE/1D-BVP/constrained solvers, software-verified outward-rounded
interval arithmetic, compressed CSR graphs, and reproducible parameter-sweep
experiments.

- **Pure-V CPU baselines:** zero external C libraries (no SuiteSparse, PETSc, SUNDIALS, or MPFI linkage).
- **Explicit numerical settings:** duplicate aggregation, solver tolerances, interval rounding/division policies, graph weights, and sweep failure rules are caller-supplied.
- **GC and `-gc none`:** owning matrices, graphs, paths, and experiment reports release memory via `destroy()`; Linux CI checks 0 leaks under ASan/LSan/UBSan.

## Installation

Add `science` and its dependencies to your `v.mod` (exact tested refs including transitive deps live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Assemble a sparse SPD matrix and solve it with Conjugate Gradient, compute an
outward-rounded interval product, and run Dijkstra on a compressed directed
graph:

```v
module main

import base.context as bctx
import base.errors
import science.graph
import science.interval
import science.solvers
import science.sparse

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

	ctx := bctx.background()
	mut x := [0.0, 0.0]
	lcfg := solvers.strict_cg_config(64, solvers.Tolerance{ abs_tol: 1e-12, rel_tol: 1e-12 })!
	rep := solvers.solve_linear_into(&ctx, &a, [1.0, 2.0], mut x, lcfg)!
	assert rep.status == .converged

	bnd := interval.mul(interval.new(1.0, 2.0)!, interval.new(3.0, 4.0)!,
		interval.strict_outward_policy())!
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
	mut path := g.shortest_path(&ctx, g.node(0)!, g.node(2)!, graph.strict_dijkstra_config())!
	defer {
		path.destroy()
	}
	assert path.is_reachable()
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('science quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/`](examples/basic/), [`examples/solvers/`](examples/solvers/)
(RK45 ODE, implicit Euler, 1D Poisson BVP, Augmented Lagrangian), and
[`examples/experiments/`](examples/experiments/) (parameter sweeps and lineage
digests), all verified leak-free with `make lsan`.

## Modules

Root module `science.v` (`import science`) exposes `science.version` and the
module error-range bounds (`error_range_min`/`error_range_max`) alongside five
submodules:

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Root](docs/modules/science.md) | `import science` | Root package metadata (`version`, error code range bounds) |
| [Sparse](docs/modules/sparse.md) | `import science.sparse` | `Csr`, `Csc`, `Coo`, `SellMatrix` (SELL-C-sigma), `SparseBuilder`, matrix-vector ops, `Preconditioner` (Identity, Jacobi, SSOR, ILU(0)) |
| [Solvers](docs/modules/solvers.md) | `import science.solvers` | `LinearSolver` (CG, BiCGSTAB, GMRES), ODE `Integrator` (RK4, RK45, implicit Euler), 1D Poisson BVP, Augmented Lagrangian |
| [Interval](docs/modules/interval.md) | `import science.interval` | Pure-value `Interval`, software-verified IEEE-754 EFT outward rounding, `Bound`, interval Newton step, `Uncertainty` |
| [Graph](docs/modules/graph.md) | `import science.graph` | Static `CsrGraph`, `ReverseIndex`, BFS / Beamer direction-optimizing BFS / 0-1 BFS / Dial / Dijkstra / Bellman-Ford / DAG shortest paths, Kahn topological sort, Tarjan SCC, Hopcroft-Karp |
| [Experiments](docs/modules/experiments.md) | `import science.experiments` | `ExperimentSpec`, versioned `Seed`, `Artifact`, `ParameterSweep`, Welford `RunReport`, wall-clock-invariant `repro_digest` |

## Scope & Limits

- **Interval arithmetic requirements:** `science.interval` uses error-free transforms without mutating FPU rounding flags; soundness assumes standard IEEE-754 binary64 round-to-nearest-even without `-ffast-math` or FMA contraction. Transcendental interval functions (`sin`, `exp`, `log`) are not included in `v0.1.0`.
- **Solver scope:** `science.solvers` covers iterative linear systems, ODEs, a 1D Dirichlet Poisson BVP, and Augmented Lagrangian optimization (not a general PDE or root-finding suite); `SolveStatus` never conflates non-convergence or step underflow with `.converged`.
- **Static graphs & in-memory experiments:** `science.graph` targets immutable CSR graphs (rebuild via `GraphBuilder` for edits); `science.experiments` records lineage in memory without persistent artifact storage or cryptographic signing in `v0.1.0`.

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md) · [Changelog](CHANGELOG.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (5 contracts / 65
cases).

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan checks, `vlint`, and
DRIFT schema validation. The mutation-backed DRIFT gate runs locally and on
protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
