# Module `science.experiments`

`import science.experiments`

Reproducible scientific experiments (`ExperimentSpec`), versioned deterministic
PRNG seeds (`Seed` over `kernels.random`), content-addressed artifacts
(`Artifact` / `ArtifactView` over `inspect.Digest` + `inspect.artifacts.ArtifactRef`),
bounded parameter sweeps (`ParameterSweep`), statistical replicate reports
(`RunReport` over `kernels.numeric` Welford moments), and optional
bounded-cardinality `observe.meters` instrumentation.

## Error Codes (`232500..232999`)

| Constant | Code | Category | Trigger |
| --- | --- | --- | --- |
| `err_invalid_policy` | `232501` | `invalid_input` | `.unset` enum, invalid clock, non-positive limits/replicates |
| `err_uninitialized` | `232502` | `invalid_input` | Zero-value or destroyed spec, seed, artifact, sweep, report, or meters |
| `err_invalid_spec` | `232503` | `invalid_input` | Empty name/protocol/version/env_label, invalid `ToolchainPin` or `input_digest` |
| `err_invalid_seed` | `232504` | `invalid_input` | `.unset` PRNG algorithm in `Seed` |
| `err_invalid_param` | `232505` | `invalid_input` | Empty parameter name or `.unset` `ParamKind` |
| `err_duplicate_param` | `232506` | `conflict` | Duplicate parameter or axis name |
| `err_invalid_artifact` | `232507` | `invalid_input` | Empty artifact name/origin/media_type or invalid digest |
| `err_invalid_sweep` | `232508` | `invalid_input` | Empty sweep, empty axis values, extraneous `shuffle_seed` on `.lexicographic`, or invalid `SweepOrder`/`SweepFailurePolicy` |
| `err_limit_exceeded` | `232509` | `limit_exceeded` | `max_trials`, `max_axes`, `max_values_per_axis`, `max_metrics`, `max_artifacts`, or `max_replicates` exceeded |
| `err_overflow` | `232510` | `invalid_input` | Cartesian grid product overflow |
| `err_nan_or_inf` | `232511` | `invalid_input` | Non-finite float parameter or metric value under `.reject` |
| `err_nil_callback` | `232512` | `invalid_input` | Nil `TrialFn` callback |
| `err_out_of_bounds` | `232513` | `invalid_input` | Out-of-bounds index on `trial_tuple_index_at` |
| `err_allocation_failed` | `232514` | `unavailable` | Backing allocation failed |

Cancellation and deadline expiration are recorded as `RunStatus.canceled` /
`RunStatus.deadline_exceeded` inside `RunReport` / `SweepReport` so provenance
and partial timing remain inspectable.

## Public Types and Policies

- **`Seed`**: pure value struct wrapping `kernels.random.Seed` +
  `kernels.random.Algorithm` (`new_seed(seed, algo) !`, `algorithm()`,
  `version_tag() string`, `derive(trial_idx u64, replicate_idx u64) !Seed`,
  `new_rng() !random.Rng`).
- **`ParamKind`**: `.unset`, `.int_val`, `.float_val`, `.bool_val`, `.str_val`.
- **`Param`** / **`ParamValue`**: typed experiment parameter (`param_int`,
  `param_float`, `param_bool`, `param_str`).
- **`ReplicateFailurePolicy`**: `.unset`, `.stop_on_first_failure`,
  `.continue_and_record`. On any failed replicate, that replicate's staged
  `TrialOutput` metrics and artifacts are discarded, the first failing error
  `(code, category)` is preserved, final `RunReport.status()` is `.failed`,
  and `MetricSummary` aggregates succeeded replicates only.
- **`ExperimentConfig`** (`validate() !`): `name`, `protocol`, `version`,
  `env_label`, `toolchain inspect.ToolchainPin`, `input_digest inspect.Digest`,
  `seed Seed`, `replicates int`, `replicate_failure_policy`, `max_metrics int`,
  `max_artifacts int`, `nan_policy kernels.NanPolicy`, `clock observe.ClockRef`,
  `params []Param`.
- **`ExperimentSpec`**: owning validated specification (`new_experiment_spec`)
  with canonical parameter-order-invariant `spec_digest() inspect.Digest` and
  non-Result accessor `param_at(i) ?Param`.
- **`Artifact`** & **`ArtifactView`** (non-owning view, no `destroy()`):
  content-addressed artifacts (`new_artifact_from_bytes`,
  `new_artifact_with_digest`, `view() ArtifactView`,
  `to_inspect_ref_into(mut dst, version, uri) !`).
- **`SweepOrder`**: `.unset`, `.lexicographic`, `.shuffled_deterministic`.
- **`SweepFailurePolicy`**: `.unset`, `.stop_on_first_failure`,
  `.continue_and_record`.
- **`SweepLimits`** (`validate() !`): `max_trials`, `max_axes`,
  `max_values_per_axis`, `max_replicates`.
- **`ParameterSweep`** (`new_parameter_sweep`): bounded multi-axis grid with
  checked Cartesian product size, `trial_tuple_index_at(exec_pos) !int`, and
  canonical tuple-index seed derivation so shuffling preserves per-tuple results.
- **`RunStatus`**: `.unset`, `.succeeded`, `.failed`, `.canceled`,
  `.deadline_exceeded`.
- **`UncertaintyKind`**: `.unset`, `.unavailable_single_sample`,
  `.standard_error_mean`.
- **`MetricSummary`**: `{ name, count, mean, min_val, max_val, uncertainty_kind }`
  with `stddev() ?f64` and `sem() ?f64` returning `none` for `count < 2`.
- **`RunReport`**: single-owner run outcome carrying `status()`, `trial_index()`,
  `spec_digest()`, `input_digest()`, `seed()`, `started_at()`, `elapsed_ns()`,
  `failure_code()`, `failure_category()`, replicate counts, `metric_at(i) ?MetricSummary`,
  `artifact_at(i) ?ArtifactView`, wall-clock-invariant `repro_digest()`, and
  full timestamped `record_digest()`.
- **`ExperimentMeters`**: optional `observe.meters.MeterRegistry` adapter
  (`new_experiment_meters` and non-mutating `new_experiment_meters_from_handles`)
  recording strictly bounded fixed label `status` in
  `{succeeded, failed, canceled, deadline_exceeded}` (never high-cardinality
  experiment names, parameter values, or digests).

## Normative Canonical Digest and `Seed.derive` Encoding

All SHA-256 digests use `inspect.sha256_bytes` over little-endian, length-prefixed,
domain-separated byte streams (zero delimiter ambiguity):

- **Primitive encoders:**
  - `u8(b)`: 1 byte.
  - `u32(n)`: 4 bytes little-endian; `u64(n)` / `i64(n)`: 8 bytes little-endian.
  - `str(s)`: `u32(s.len)` followed by the exact raw bytes of `s`.
  - `f64(v)`: normalize `-0.0` to `+0.0` (`0x0000000000000000`), canonicalize
    any `NaN` to quiet `NaN` (`0x7ff8000000000000`), then write `u64(bits)`.
  - `digest(d)`: raw 32 bytes `d.bytes()`.
- **`spec_digest`:** domain `'science.experiments.spec.v1\0'`, followed by
  `str(name)`, `str(protocol)`, `str(version)`, `str(env_label)`,
  `str(toolchain.v_version)`, `str(toolchain.v_commit)`, `str(toolchain.c_compiler)`,
  `str(toolchain.target_os)`, `str(toolchain.target_arch)`, `digest(input_digest)`,
  `str(seed.version_tag())`, `u64(seed.raw.lo)`, `u64(seed.raw.hi)`,
  `u32(replicates)`, `u32(max_metrics)`, `u32(max_artifacts)`, `u8(nan_policy)`,
  `u8(replicate_failure_policy)`, `u32(params.len)`, then each parameter sorted
  bytewise ascending by `name`: `str(p.name)`, `u8(p.value.kind)`, and typed
  payload (`i64`, `f64`, `u8(0|1)`, or `str`). Borrowed `clock` is excluded.
- **`repro_digest` (wall-clock invariant):** domain `'science.experiments.repro.v1\0'`,
  `digest(spec_digest)`, `u64(trial_index)`, `u8(status)`, `i64(failure_code)`,
  `u32(failure_category.int())`, `u32(rep_attempted)`, `u32(rep_succeeded)`,
  `u32(rep_failed)`, `u32(summaries.len)`, each `MetricSummary` sorted bytewise
  by `name`: `str(name)`, `u32(count)`, `u8(uncertainty_kind)`, `f64(mean)`,
  `f64(stddev_or_0)`, `f64(sem_or_0)`, `f64(min_val)`, `f64(max_val)`,
  `u32(arts.len)`, each `Artifact` sorted by `(name, origin, media_type, digest_bytes)`:
  `str(name)`, `str(origin)`, `str(media_type)`, `u64(byte_len)`, `digest(digest)`.
- **`record_digest`:** domain `'science.experiments.record.v1\0'`,
  `digest(repro_digest)`, `i64(started_at.unix_seconds())`,
  `u32(started_at.nanosecond())`, `u64(elapsed_ns)`.
- **`SweepReport.repro_digest`:** domain `'science.experiments.sweep.v1\0'`,
  `u8(status)`, `u32(planned)`, `u32(executed)`, `u32(succeeded)`, `u32(failed)`,
  `u32(results.len)`, followed by each executed `RunReport`'s `digest(repro_digest)`
  in execution order.
- **`Seed.derive(trial_index, replicate_index)`:** SplitMix64 mixing function
  `sm64(x) = ((z ^ (z >> 31)))` where `z = ((y ^ (y >> 27)) * 0x94d049bb133111eb)`
  and `y = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9` (wrapping `u64` arithmetic):
  - `k = u64(algo) * 0x9e3779b97f4a7c15`
  - `lo = sm64((raw.lo ^ k ^ (trial_index * 0xbf58476d1ce4e5b9)) + 0x9e3779b97f4a7c15)`
  - `hi = sm64((raw.hi ^ lo ^ (replicate_index * 0x94d049bb133111eb)) + 0x9e3779b97f4a7c15)`
  returning `Seed{ raw: Seed{ lo: lo, hi: hi }, algo: algo }`.

## Operations

- `run(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr) !RunReport`
- `run_with_meters(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !RunReport`
- `run_sweep(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr) !SweepReport`
- `run_sweep_with_meters(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !SweepReport`
