module experiments

import base.clock
import base.context as bctx
import base.errors
import inspect
import kernels
import observe.meters

// RunStatus classifies the outcome of an experiment or trial run explicitly.
// Zero value `.unset` is invalid.
pub enum RunStatus {
	unset
	succeeded
	failed
	canceled
	deadline_exceeded
}

// UncertaintyKind classifies statistical uncertainty availability across replicates.
// Single-sample runs (`count == 1`) report `.unavailable_single_sample` and never
// fabricate zero variance. Zero value `.unset` is invalid.
pub enum UncertaintyKind {
	unset
	unavailable_single_sample
	standard_error_mean
}

// MetricSummary aggregates a named scalar metric across succeeded replicates.
// `stddev()` and `sem()` return `none` when `uncertainty_kind == .unavailable_single_sample`,
// preventing single-sample runs from being misread as zero variance.
pub struct MetricSummary {
pub:
	name             string
	count            int
	mean             f64
	min_val          f64
	max_val          f64
	uncertainty_kind UncertaintyKind
mut:
	stddev_val f64
	sem_val    f64
}

// stddev returns the sample standard deviation (`ddof = 1`), or `none` when `count < 2`.
pub fn (m MetricSummary) stddev() ?f64 {
	if m.uncertainty_kind != .standard_error_mean || m.count < 2 {
		return none
	}
	return m.stddev_val
}

// sem returns the standard error of the mean (`stddev / sqrt(count)`), or `none` when `count < 2`.
pub fn (m MetricSummary) sem() ?f64 {
	if m.uncertainty_kind != .standard_error_mean || m.count < 2 {
		return none
	}
	return m.sem_val
}

// TrialInput passes the deterministic replicate Seed, canonical tuple index, replicate index,
// and effective parameters into a user `TrialFn`. Borrowed for the duration of the callback.
pub struct TrialInput {
pub:
	seed            Seed
	trial_index     u64
	replicate_index int
mut:
	params []Param
}

// param_count returns the number of parameters available to the trial.
pub fn (t &TrialInput) param_count() int {
	return t.params.len
}

// param_at returns a borrowed view of the i-th effective parameter, or `none` if out of bounds.
pub fn (t &TrialInput) param_at(index int) ?Param {
	if index < 0 || index >= t.params.len {
		return none
	}
	return t.params[index]
}

// find_param looks up an effective parameter by name, returning none if absent.
pub fn (t &TrialInput) find_param(name string) ?Param {
	for p in t.params {
		if p.name == name {
			return p
		}
	}
	return none
}

struct RecordedMetric {
mut:
	name  string
	value f64
}

// TrialOutput collects bounded scalar metrics and content-addressed Artifacts
// emitted by a single replicate execution of `TrialFn`.
// If a replicate fails, all staged entries in TrialOutput are discarded cleanly.
pub struct TrialOutput {
mut:
	max_metrics   int
	max_artifacts int
	nan_pol       kernels.NanPolicy
	metrics       []RecordedMetric
	arts          []Artifact
	initialized   bool
}

// record_metric records a named scalar metric (enforcing `max_metrics` and `nan_policy`, error-atomic).
pub fn (mut o TrialOutput) record_metric(name string, value f64) ! {
	_ = name
	_ = value
	if !o.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized trial output')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// record_artifact_bytes hashes `payload` via `inspect.sha256_bytes` and records
// an owned Artifact (enforcing `max_artifacts`, error-atomic).
pub fn (mut o TrialOutput) record_artifact_bytes(name string, origin string, media_type string, payload []u8) ! {
	_ = name
	_ = origin
	_ = media_type
	_ = payload
	if !o.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized trial output')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// TrialFn executes one deterministic replicate of an experiment.
// `user_data` is caller-owned context passed last.
pub type TrialFn = fn (ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) !

// RunReport owns the full provenance, statistical metric summaries, artifacts,
// timing, failure diagnostics, and reproducibility/record digests of one experiment run.
// If any replicate fails, `status()` is `.failed` and `failure_code()`/`failure_category()`
// record the first failing replicate while `summaries` aggregate succeeded replicates only.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct RunReport {
mut:
	stat          RunStatus
	tuple_idx     u64
	spec_dig      inspect.Digest
	in_dig        inspect.Digest
	repro_dig     inspect.Digest
	rec_dig       inspect.Digest
	run_seed      Seed
	started       clock.Timestamp
	elapsed       u64
	fail_code     int
	fail_cat      errors.Code
	rep_attempted int
	rep_succeeded int
	rep_failed    int
	summaries     []MetricSummary
	arts          []Artifact
	initialized   bool
}

// is_valid reports whether r holds a live experiment RunReport.
pub fn (r &RunReport) is_valid() bool {
	return r.initialized && r.stat != .unset
}

// status returns the explicit RunStatus of r.
pub fn (r &RunReport) status() RunStatus {
	return if r.is_valid() { r.stat } else { .unset }
}

// trial_index returns the canonical lexicographic tuple index for this run (0 for standalone runs).
pub fn (r &RunReport) trial_index() u64 {
	return if r.is_valid() { r.tuple_idx } else { 0 }
}

// spec_digest returns the canonical SHA-256 digest of the executed ExperimentSpec.
pub fn (r &RunReport) spec_digest() inspect.Digest {
	return if r.is_valid() { r.spec_dig } else { inspect.Digest{} }
}

// input_digest returns the recorded input dataset digest.
pub fn (r &RunReport) input_digest() inspect.Digest {
	return if r.is_valid() { r.in_dig } else { inspect.Digest{} }
}

// repro_digest returns the wall-clock-invariant lineage digest covering spec,
// seed, status, failure code, canonical metric summaries, and sorted artifact digests.
pub fn (r &RunReport) repro_digest() inspect.Digest {
	return if r.is_valid() { r.repro_dig } else { inspect.Digest{} }
}

// record_digest returns the full record digest including wall-clock `started_at` and `elapsed_ns`.
pub fn (r &RunReport) record_digest() inspect.Digest {
	return if r.is_valid() { r.rec_dig } else { inspect.Digest{} }
}

// seed returns the base Seed used for this run.
pub fn (r &RunReport) seed() Seed {
	return if r.is_valid() { r.run_seed } else { Seed{} }
}

// started_at returns the wall-clock Timestamp captured at run start.
pub fn (r &RunReport) started_at() clock.Timestamp {
	return if r.is_valid() { r.started } else { clock.Timestamp{} }
}

// elapsed_ns returns the monotonic elapsed duration in nanoseconds.
pub fn (r &RunReport) elapsed_ns() u64 {
	return if r.is_valid() { r.elapsed } else { 0 }
}

// failure_code returns the first recorded failing replicate error code (0 when succeeded).
pub fn (r &RunReport) failure_code() int {
	return if r.is_valid() { r.fail_code } else { 0 }
}

// failure_category returns the first recorded failing replicate `base.errors.Code` (`.unknown` when succeeded).
pub fn (r &RunReport) failure_category() errors.Code {
	return if r.is_valid() { r.fail_cat } else { .unknown }
}

// replicates_attempted returns the total replicates started.
pub fn (r &RunReport) replicates_attempted() int {
	return if r.is_valid() { r.rep_attempted } else { 0 }
}

// replicates_succeeded returns the count of succeeded replicates.
pub fn (r &RunReport) replicates_succeeded() int {
	return if r.is_valid() { r.rep_succeeded } else { 0 }
}

// replicates_failed returns the count of failed replicates.
pub fn (r &RunReport) replicates_failed() int {
	return if r.is_valid() { r.rep_failed } else { 0 }
}

// metric_count returns the number of aggregated MetricSummary entries.
pub fn (r &RunReport) metric_count() int {
	return if r.is_valid() { r.summaries.len } else { 0 }
}

// metric_at returns a borrowed view of the i-th MetricSummary, or `none` if out of bounds.
pub fn (r &RunReport) metric_at(index int) ?MetricSummary {
	if !r.is_valid() || index < 0 || index >= r.summaries.len {
		return none
	}
	return r.summaries[index]
}

// find_metric returns a borrowed view of the named MetricSummary, or none if absent.
pub fn (r &RunReport) find_metric(name string) ?MetricSummary {
	if !r.is_valid() {
		return none
	}
	for m in r.summaries {
		if m.name == name {
			return m
		}
	}
	return none
}

// artifact_count returns the number of recorded Artifacts from succeeded replicates.
pub fn (r &RunReport) artifact_count() int {
	return if r.is_valid() { r.arts.len } else { 0 }
}

// artifact_at returns a non-owning ArtifactView for the i-th recorded Artifact, or `none` if out of bounds.
pub fn (r &RunReport) artifact_at(index int) ?ArtifactView {
	if !r.is_valid() || index < 0 || index >= r.arts.len {
		return none
	}
	return r.arts[index].view()
}

// destroy releases all owned metric names and artifacts idempotently (safe on partial init).
pub fn (mut r RunReport) destroy() {
	unsafe {
		for i := 0; i < r.summaries.len; i++ {
			if r.summaries[i].name.len > 0 {
				r.summaries[i].name.free()
			}
		}
		if r.summaries.cap > 0 {
			r.summaries.free()
		}
		for i := 0; i < r.arts.len; i++ {
			r.arts[i].destroy()
		}
		if r.arts.cap > 0 {
			r.arts.free()
		}
	}
	r = RunReport{}
}

// SweepReport owns all per-trial `RunReport` records and aggregate sweep status.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct SweepReport {
mut:
	stat        RunStatus
	n_planned   int
	n_executed  int
	n_succeeded int
	n_failed    int
	results     []RunReport
	sweep_dig   inspect.Digest
	initialized bool
}

// is_valid reports whether sr holds a live SweepReport.
pub fn (sr &SweepReport) is_valid() bool {
	return sr.initialized && sr.stat != .unset
}

// status returns the overall SweepReport status.
pub fn (sr &SweepReport) status() RunStatus {
	return if sr.is_valid() { sr.stat } else { .unset }
}

// planned_trials returns the total trials planned by the sweep.
pub fn (sr &SweepReport) planned_trials() int {
	return if sr.is_valid() { sr.n_planned } else { 0 }
}

// executed_trials returns the number of trials executed before completion or stop.
pub fn (sr &SweepReport) executed_trials() int {
	return if sr.is_valid() { sr.n_executed } else { 0 }
}

// succeeded_trials returns the number of trials that completed with `.succeeded`.
pub fn (sr &SweepReport) succeeded_trials() int {
	return if sr.is_valid() { sr.n_succeeded } else { 0 }
}

// failed_trials returns the number of trials that completed with `.failed`.
pub fn (sr &SweepReport) failed_trials() int {
	return if sr.is_valid() { sr.n_failed } else { 0 }
}

// repro_digest returns the wall-clock-invariant aggregate SHA-256 digest of sr.
pub fn (sr &SweepReport) repro_digest() inspect.Digest {
	return if sr.is_valid() { sr.sweep_dig } else { inspect.Digest{} }
}

// result_at returns a borrowed pointer to the i-th executed trial RunReport, or `none` if out of bounds.
pub fn (sr &SweepReport) result_at(index int) ?&RunReport {
	if !sr.is_valid() || index < 0 || index >= sr.results.len {
		return none
	}
	return &sr.results[index]
}

// destroy releases all owned trial RunReports idempotently (safe on partial init).
pub fn (mut sr SweepReport) destroy() {
	for i := 0; i < sr.results.len; i++ {
		sr.results[i].destroy()
	}
	if sr.results.cap > 0 {
		unsafe { sr.results.free() }
	}
	sr = SweepReport{}
}

// ExperimentMeters binds explicit `observe.meters` counters and duration histograms
// using a strictly bounded fixed label set (`status` in `{succeeded, failed, canceled, deadline_exceeded}`).
// Single owner of its cloned `MeterRegistry` handle; call `destroy()` idempotently.
pub struct ExperimentMeters {
mut:
	reg            meters.MeterRegistry
	trials_total   meters.CounterHandle
	failures_total meters.CounterHandle
	duration_ms    meters.HistogramHandle
	initialized    bool
}

// new_experiment_meters registers the 3 standard experiment instruments on `reg`
// (`science_experiments_trials_total`, `science_experiments_failures_total`,
// `science_experiments_duration_ms`). For shared registries or repeated adapters,
// register handles once and use `new_experiment_meters_from_handles`.
pub fn new_experiment_meters(reg meters.MeterRegistry) !ExperimentMeters {
	_ = reg
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// new_experiment_meters_from_handles binds pre-registered `observe.meters` handles
// without mutating `reg` (safe for shared registries and atomic construction).
pub fn new_experiment_meters_from_handles(reg meters.MeterRegistry, trials_total meters.CounterHandle, failures_total meters.CounterHandle, duration_ms meters.HistogramHandle) !ExperimentMeters {
	_ = reg
	_ = trials_total
	_ = failures_total
	_ = duration_ms
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether em holds live registered meter handles.
pub fn (em &ExperimentMeters) is_valid() bool {
	return em.initialized && em.trials_total.is_valid() && em.failures_total.is_valid()
		&& em.duration_ms.is_valid()
}

// destroy releases the cloned `MeterRegistry` handle without closing the caller's registry.
pub fn (mut em ExperimentMeters) destroy() {
	if em.initialized {
		em.reg.destroy()
	}
	em = ExperimentMeters{}
}

// run executes `spec` for `spec.replicates()` replicates using deterministic derived seeds
// and cooperative `ctx`, returning an owned RunReport recording metrics, artifacts, and failures.
pub fn run(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr) !RunReport {
	_ = ctx
	_ = spec
	_ = runner
	_ = user_data
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// run_with_meters executes `spec` like `run` while recording trial/failure counts and
// elapsed duration into `em`.
pub fn run_with_meters(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !RunReport {
	_ = ctx
	_ = spec
	_ = runner
	_ = user_data
	_ = em
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// run_sweep executes `sweep` over `base_spec` checking cooperative `ctx` and
// honoring `sweep.failure_policy()`.
pub fn run_sweep(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr) !SweepReport {
	_ = ctx
	_ = base_spec
	_ = sweep
	_ = runner
	_ = user_data
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// run_sweep_with_meters executes `sweep` like `run_sweep` while recording telemetry into `em`.
pub fn run_sweep_with_meters(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !SweepReport {
	_ = ctx
	_ = base_spec
	_ = sweep
	_ = runner
	_ = user_data
	_ = em
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
