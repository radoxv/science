# Verification Strategy

`radoxv/science` pairs native unit, boundary, and law tests with `-gc none`
sanitizer runs, external consumer probes, `vlint` static analysis, and DRIFT
contract verification.

## Test Layers

| Layer | Command | What it proves | Claim boundary |
| --- | --- | --- | --- |
| Import DAG | `make check-imports` | Acyclic internal DAG and strict runtime allow-list | Direct source imports; not full VPM resolution |
| Documentation | `make check-docs` | Version parity, module docs, Markdown links, README Quick Start `-W -gc none -check` | Syntax/type-check of Quick Start; not full runtime coverage |
| External consumer | `make ext-probe` | External `VMODULES` consumer compiles and executes all 5 submodules under GC and `-gc none` + ASan/LSan/UBSan | Smoke coverage of public import/link/run boundary |
| Format & vet | `make fmt`, `make vet` | `v fmt -verify` and zero `v vet` diagnostics across all `.v` files including `*_test.v` | Formatting and static vet rules only |
| Unit & negative tests | `make test` | Positive, boundary, error-code, and error-atomicity tests across all modules + runnable examples | Fixed deterministic cases |
| Law & oracle tests | `make test` (`*_laws_test.v`) | Pinned-seed differential/metamorphic checks against independent dense, analytical, exact-rational, and Floyd-Warshall oracles | Bounded pinned seeds, not formal proof |
| Manual-memory sanitizers | `make lsan` | Zero leaks and zero UB under `-gc none` + GCC ASan/LSan/UBSan for every `*_test.v` and example | Executed paths only |
| Static lint | `make lint` | Zero diagnostics under `vlint.toml` (`version = 2`, `--fail-on-warn --check-suppressions`) | Static heuristics configured in `vlint.toml` |
| DRIFT contracts | `make drift-check`, `make drift-gate` | Schema validity, bridge observations, and contract mutant sensitivity across 5 contracts / 59 cases | Scoped to approved contract cases |

## Opt-in Countergreen Replay

For an opt-in pre-merge test-adequacy review on a green diff, use
`make countergreen` with `COUNTERGREEN_DIR` and `COUNTERGREEN_CONFIG` resolving
outside this repository checkout. Optionally set `COUNTERGREEN_RUNNER` to an
external runner policy TOML file path (leave empty to use Countergreen policy
discovery) and pass replay arguments such as `--base-ref <PHASE3_BASE_SHA>
--head-ref HEAD --out-dir /abs/path --expected-source-kind ...` via
`COUNTERGREEN_ARGS`. This target is opt-in and never part of `make check`.
