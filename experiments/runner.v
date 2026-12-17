module experiments

import base.clock
import base.context as bctx
import base.errors
import inspect
import kernels
import kernels.numeric
import math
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
	if !o.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized trial output')
	}
	if name == '' {
		return errors.new_literal(err_invalid_param, .invalid_input, 'metric name cannot be empty')
	}
	if u64(name.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'metric name length exceeds u32 canonical limit')
	}
	if o.nan_pol == .reject && !math.is_finite(value) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite metric value under reject policy')
	}
	for m in o.metrics {
		if m.name == name {
			return errors.new_literal(err_duplicate_param, .conflict, 'duplicate metric name within replicate')
		}
	}
	if o.metrics.len >= o.max_metrics {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'metric count exceeds max_metrics')
	}
	o.metrics << RecordedMetric{
		name:  name.clone()
		value: value
	}
}

// record_artifact_bytes hashes `payload` via `inspect.sha256_bytes` and records
// an owned Artifact (enforcing `max_artifacts`, error-atomic).
pub fn (mut o TrialOutput) record_artifact_bytes(name string, origin string, media_type string, payload []u8) ! {
	if !o.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized trial output')
	}
	if o.arts.len >= o.max_artifacts {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'artifact count exceeds max_artifacts')
	}
	art := new_artifact_from_bytes(name, origin, media_type, payload)!
	o.arts << art
}

fn (mut o TrialOutput) destroy() {
	unsafe {
		for i := 0; i < o.metrics.len; i++ {
			if o.metrics[i].name.len > 0 {
				o.metrics[i].name.free()
			}
		}
		if o.metrics.cap > 0 {
			o.metrics.free()
		}
		for i := 0; i < o.arts.len; i++ {
			o.arts[i].destroy()
		}
		if o.arts.cap > 0 {
			o.arts.free()
		}
	}
	o = TrialOutput{}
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

// replicates_attempted returns the total replicates started (may exceed
// `replicates_succeeded() + replicates_failed()` by 1 when canceled during a replicate callback).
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
// (`science_experiments_duration_ms`, `science_experiments_trials_total`,
// `science_experiments_failures_total`). Because `observe.meters.MeterRegistry`
// registers instruments sequentially without public capacity reservation or
// rollback, convenience registration is non-atomic if `reg` exhausts `max_metrics`
// mid-sequence; for shared registries or strict atomicity, pre-register handles
// once and use `new_experiment_meters_from_handles`.
pub fn new_experiment_meters(reg meters.MeterRegistry) !ExperimentMeters {
	if reg.is_closed() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'closed meter registry')
	}
	mut snap := reg.snapshot() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized meter registry')
	}
	defer {
		snap.destroy()
	}
	for m in snap.metrics {
		if m.name == 'science_experiments_trials_total'
			|| m.name == 'science_experiments_failures_total'
			|| m.name == 'science_experiments_duration_ms' {
			return errors.new_literal(err_duplicate_param, .conflict, 'experiment meter name already registered')
		}
	}
	mut cloned := reg.clone_handle() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized meter registry')
	}
	bounds := [1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0]
	defer {
		unsafe { bounds.free() }
	}
	dur_h := cloned.register_histogram('science_experiments_duration_ms', 'ms', 'Experiment trial duration in milliseconds',
		bounds) or {
		cloned.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to register duration_ms histogram')
	}
	trials_h := cloned.register_counter('science_experiments_trials_total', '1', 'Total experiment trials executed by status') or {
		cloned.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to register trials_total counter')
	}
	failures_h := cloned.register_counter('science_experiments_failures_total', '1', 'Total failed experiment trials by status') or {
		cloned.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to register failures_total counter')
	}
	return ExperimentMeters{
		reg:            cloned
		trials_total:   trials_h
		failures_total: failures_h
		duration_ms:    dur_h
		initialized:    true
	}
}

fn verify_counter_belongs_to_registry(reg meters.MeterRegistry, h meters.CounterHandle) ! {
	bad_lbl := [meters.Label{
		key:   ''
		value: ''
	}]
	defer {
		unsafe { bad_lbl.free() }
	}
	if _ := reg.counter_add(h, 0, bad_lbl) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'unexpected counter probe acceptance')
	} else {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == meters.err_closed {
			return errors.new_literal(err_uninitialized, .invalid_input, 'closed meter registry')
		}
		if code != meters.err_invalid_label {
			return errors.new_literal(err_uninitialized, .invalid_input, 'counter handle does not belong to meter registry')
		}
	}
}

fn verify_histogram_belongs_to_registry(reg meters.MeterRegistry, h meters.HistogramHandle) ! {
	empty_lbls := []meters.Label{}
	defer {
		unsafe { empty_lbls.free() }
	}
	if _ := reg.histogram_observe(h, math.nan(), empty_lbls) {
		return errors.new_literal(err_uninitialized, .invalid_input, 'unexpected histogram probe acceptance')
	} else {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == meters.err_closed {
			return errors.new_literal(err_uninitialized, .invalid_input, 'closed meter registry')
		}
		if code != meters.err_nan_or_inf {
			return errors.new_literal(err_uninitialized, .invalid_input, 'histogram handle does not belong to meter registry')
		}
	}
}

// new_experiment_meters_from_handles binds pre-registered `observe.meters` handles
// without mutating `reg` (safe for shared registries and atomic construction).
pub fn new_experiment_meters_from_handles(reg meters.MeterRegistry, trials_total meters.CounterHandle, failures_total meters.CounterHandle, duration_ms meters.HistogramHandle) !ExperimentMeters {
	if reg.is_closed() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'closed meter registry')
	}
	if !trials_total.is_valid() || !failures_total.is_valid() || !duration_ms.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'invalid meter handle')
	}
	mut cloned := reg.clone_handle() or {
		errors.destroy_error(err)
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized meter registry')
	}
	verify_counter_belongs_to_registry(cloned, trials_total) or {
		cloned.destroy()
		return err
	}
	verify_counter_belongs_to_registry(cloned, failures_total) or {
		cloned.destroy()
		return err
	}
	verify_histogram_belongs_to_registry(cloned, duration_ms) or {
		cloned.destroy()
		return err
	}
	return ExperimentMeters{
		reg:            cloned
		trials_total:   trials_total
		failures_total: failures_total
		duration_ms:    duration_ms
		initialized:    true
	}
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

fn status_label_value(st RunStatus) string {
	return match st {
		.succeeded { 'succeeded' }
		.failed { 'failed' }
		.canceled { 'canceled' }
		.deadline_exceeded { 'deadline_exceeded' }
		.unset { 'unset' }
	}
}

fn (mut em ExperimentMeters) record_trial(st RunStatus, elapsed_ns u64) ! {
	if !em.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment meters')
	}
	lbls := [meters.Label{
		key:   'status'
		value: status_label_value(st)
	}]
	defer {
		unsafe { lbls.free() }
	}
	em.reg.counter_inc(em.trials_total, lbls) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to increment trials_total')
	}
	if st == .failed {
		em.reg.counter_inc(em.failures_total, lbls) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to increment failures_total')
		}
	}
	dur_ms := f64(elapsed_ns) / 1_000_000.0
	em.reg.histogram_observe(em.duration_ms, dur_ms, lbls) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to observe duration_ms')
	}
}

struct MetricBucket {
mut:
	name   string
	values []f64
}

fn find_bucket_idx(buckets []MetricBucket, name string) int {
	for i := 0; i < buckets.len; i++ {
		if buckets[i].name == name {
			return i
		}
	}
	return -1
}

fn sort_buckets_by_name(mut buckets []MetricBucket) {
	for i := 1; i < buckets.len; i++ {
		key := buckets[i]
		mut j := i - 1
		for j >= 0 && buckets[j].name > key.name {
			buckets[j + 1] = buckets[j]
			j--
		}
		buckets[j + 1] = key
	}
}

fn compare_artifact_canonical(a &Artifact, b &Artifact) int {
	if a.art_name < b.art_name {
		return -1
	}
	if a.art_name > b.art_name {
		return 1
	}
	if a.art_origin < b.art_origin {
		return -1
	}
	if a.art_origin > b.art_origin {
		return 1
	}
	if a.art_media < b.art_media {
		return -1
	}
	if a.art_media > b.art_media {
		return 1
	}
	ab := a.art_digest.bytes()
	bb := b.art_digest.bytes()
	for i := 0; i < 32; i++ {
		if ab[i] < bb[i] {
			return -1
		}
		if ab[i] > bb[i] {
			return 1
		}
	}
	return 0
}

fn compute_repro_digest(rep RunReport) inspect.Digest {
	domain := 'science.experiments.repro.v1'
	mut art_order := []int{cap: rep.arts.len}
	defer {
		unsafe { art_order.free() }
	}
	for i := 0; i < rep.arts.len; i++ {
		art_order << i
	}
	for i := 1; i < art_order.len; i++ {
		key_idx := art_order[i]
		mut j := i - 1
		for j >= 0 && compare_artifact_canonical(&rep.arts[art_order[j]], &rep.arts[key_idx]) > 0 {
			art_order[j + 1] = art_order[j]
			j--
		}
		art_order[j + 1] = key_idx
	}

	mut total_len := domain.len + 1 + 32 + 8 + 1 + 8 + 4 + 4 + 4 + 4 + 4
	for m in rep.summaries {
		total_len += 4 + m.name.len + 4 + 1 + 8 * 5
	}
	total_len += 4
	for idx in art_order {
		a := &rep.arts[idx]
		total_len += 4 + a.art_name.len + 4 + a.art_origin.len + 4 + a.art_media.len + 8 + 32
	}

	mut buf := []u8{cap: total_len}
	defer {
		unsafe { buf.free() }
	}
	append_raw_str(mut buf, domain)
	buf << u8(0)
	append_digest_raw(mut buf, rep.spec_dig)
	append_u64_le(mut buf, rep.tuple_idx)
	buf << u8(rep.stat)
	append_i64_le(mut buf, i64(rep.fail_code))
	append_u32_le(mut buf, u32(rep.fail_cat.int()))
	append_u32_le(mut buf, u32(rep.rep_attempted))
	append_u32_le(mut buf, u32(rep.rep_succeeded))
	append_u32_le(mut buf, u32(rep.rep_failed))
	append_u32_le(mut buf, u32(rep.summaries.len))
	for m in rep.summaries {
		append_lp_str(mut buf, m.name)
		append_u32_le(mut buf, u32(m.count))
		buf << u8(m.uncertainty_kind)
		append_f64_le(mut buf, m.mean)
		append_f64_le(mut buf, if m.uncertainty_kind == .standard_error_mean && m.count >= 2 {
			m.stddev_val
		} else {
			0.0
		})
		append_f64_le(mut buf, if m.uncertainty_kind == .standard_error_mean && m.count >= 2 {
			m.sem_val
		} else {
			0.0
		})
		append_f64_le(mut buf, m.min_val)
		append_f64_le(mut buf, m.max_val)
	}
	append_u32_le(mut buf, u32(art_order.len))
	for idx in art_order {
		a := &rep.arts[idx]
		append_lp_str(mut buf, a.art_name)
		append_lp_str(mut buf, a.art_origin)
		append_lp_str(mut buf, a.art_media)
		append_u64_le(mut buf, a.art_bytes)
		append_digest_raw(mut buf, a.art_digest)
	}
	return inspect.sha256_bytes(buf)
}

fn compute_record_digest(rep RunReport) inspect.Digest {
	domain := 'science.experiments.record.v1'
	total_len := domain.len + 1 + 32 + 8 + 4 + 8
	mut buf := []u8{cap: total_len}
	defer {
		unsafe { buf.free() }
	}
	append_raw_str(mut buf, domain)
	buf << u8(0)
	append_digest_raw(mut buf, rep.repro_dig)
	append_i64_le(mut buf, rep.started.unix_seconds())
	append_u32_le(mut buf, u32(rep.started.nanoseconds()))
	append_u64_le(mut buf, rep.elapsed)
	return inspect.sha256_bytes(buf)
}

fn compute_sweep_repro_digest(sr SweepReport) inspect.Digest {
	domain := 'science.experiments.sweep.v1'
	total_len := domain.len + 1 + 1 + 4 * 5 + 32 * sr.results.len
	mut buf := []u8{cap: total_len}
	defer {
		unsafe { buf.free() }
	}
	append_raw_str(mut buf, domain)
	buf << u8(0)
	buf << u8(sr.stat)
	append_u32_le(mut buf, u32(sr.n_planned))
	append_u32_le(mut buf, u32(sr.n_executed))
	append_u32_le(mut buf, u32(sr.n_succeeded))
	append_u32_le(mut buf, u32(sr.n_failed))
	append_u32_le(mut buf, u32(sr.results.len))
	for i := 0; i < sr.results.len; i++ {
		append_digest_raw(mut buf, sr.results[i].repro_dig)
	}
	return inspect.sha256_bytes(buf)
}

fn run_single_trial(ctx &bctx.Context, spec ExperimentSpec, trial_idx u64, runner TrialFn, user_data voidptr) !RunReport {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
	}
	if !spec.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment spec')
	}
	if runner == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil trial callback')
	}
	started_at := spec.clk.now_wall() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to read wall clock')
	}
	start_mono := spec.clk.now_mono_ns() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to read monotonic clock')
	}

	mut rep := RunReport{
		stat:      .succeeded
		tuple_idx: trial_idx
		spec_dig:  spec.digest
		in_dig:    spec.in_digest
		run_seed:  spec.base_seed
		started:   started_at
		arts:      []Artifact{cap: spec.lim_artifacts}
	}

	mut buckets := []MetricBucket{cap: spec.lim_metrics}
	defer {
		unsafe {
			for i := 0; i < buckets.len; i++ {
				if buckets[i].name.len > 0 {
					buckets[i].name.free()
				}
				if buckets[i].values.cap > 0 {
					buckets[i].values.free()
				}
			}
			if buckets.cap > 0 {
				buckets.free()
			}
		}
	}

	mut has_failure := false
	for r := 0; r < spec.n_replicates; r++ {
		if _ := ctx.check() {
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == bctx.err_deadline_exceeded {
				rep.stat = .deadline_exceeded
			} else {
				rep.stat = .canceled
			}
			break
		}
		rep_seed := spec.base_seed.derive(trial_idx, u64(r)) or {
			rep.destroy()
			return err
		}
		t_input := TrialInput{
			seed:            rep_seed
			trial_index:     trial_idx
			replicate_index: r
			params:          spec.sorted_params
		}
		mut t_out := TrialOutput{
			max_metrics:   spec.lim_metrics
			max_artifacts: spec.lim_artifacts
			nan_pol:       spec.nan_pol
			metrics:       []RecordedMetric{cap: spec.lim_metrics}
			arts:          []Artifact{cap: spec.lim_artifacts}
			initialized:   true
		}
		rep.rep_attempted++
		if _ := runner(ctx, &t_input, mut t_out, user_data) {
		} else {
			err_code := errors.code_of(err)
			err_cat := errors.category_of(err)
			errors.destroy_error(err)
			t_out.destroy()
			if _ := ctx.check() {
			} else {
				ctx_code := errors.code_of(err)
				errors.destroy_error(err)
				rep.stat = if ctx_code == bctx.err_deadline_exceeded {
					RunStatus.deadline_exceeded
				} else {
					RunStatus.canceled
				}
				break
			}
			if !has_failure {
				rep.fail_code = err_code
				rep.fail_cat = err_cat
				has_failure = true
			}
			rep.rep_failed++
			if spec.rep_fail_pol == .stop_on_first_failure {
				break
			}
			continue
		}

		// Honor cancellation/deadline triggered during callback before checking aggregate limits.
		if _ := ctx.check() {
		} else {
			ctx_code := errors.code_of(err)
			errors.destroy_error(err)
			t_out.destroy()
			rep.stat = if ctx_code == bctx.err_deadline_exceeded {
				RunStatus.deadline_exceeded
			} else {
				RunStatus.canceled
			}
			break
		}

		// Check aggregate limits before committing replicate outputs.
		mut limit_hit := rep.arts.len + t_out.arts.len > spec.lim_artifacts
		if !limit_hit {
			mut new_names := 0
			for m in t_out.metrics {
				if find_bucket_idx(buckets, m.name) < 0 {
					new_names++
				}
			}
			if buckets.len + new_names > spec.lim_metrics {
				limit_hit = true
			}
		}
		if limit_hit {
			if !has_failure {
				rep.fail_code = err_limit_exceeded
				rep.fail_cat = .limit_exceeded
				has_failure = true
			}
			t_out.destroy()
			rep.rep_failed++
			if spec.rep_fail_pol == .stop_on_first_failure {
				break
			}
			continue
		}

		rep.rep_succeeded++
		for m in t_out.metrics {
			bidx := find_bucket_idx(buckets, m.name)
			if bidx >= 0 {
				if buckets[bidx].values.len < buckets[bidx].values.cap {
					buckets[bidx].values << m.value
				}
			} else {
				mut vals := []f64{cap: spec.n_replicates}
				vals << m.value
				buckets << MetricBucket{
					name:   clone_str(m.name)
					values: vals
				}
			}
		}
		for i := 0; i < t_out.arts.len; i++ {
			rep.arts << t_out.arts[i]
			t_out.arts[i] = Artifact{}
		}
		t_out.destroy()
	}

	if rep.stat == .succeeded && rep.rep_failed > 0 {
		rep.stat = .failed
	}
	end_mono := spec.clk.now_mono_ns() or {
		rep.destroy()
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'failed to read monotonic clock')
	}
	rep.elapsed = if end_mono >= start_mono { end_mono - start_mono } else { 0 }

	sort_buckets_by_name(mut buckets)
	rep.summaries = []MetricSummary{cap: buckets.len}
	for i := 0; i < buckets.len; i++ {
		cnt := buckets[i].values.len
		mut mean_failed := false
		m_val := numeric.mean(buckets[i].values, spec.nan_pol) or {
			errors.destroy_error(err)
			mean_failed = true
			0.0
		}
		if mean_failed {
			if rep.stat == .succeeded {
				rep.stat = .failed
				if !has_failure {
					rep.fail_code = err_nan_or_inf
					rep.fail_cat = .invalid_input
					has_failure = true
				}
			}
			continue
		}
		mut min_v := buckets[i].values[0]
		mut max_v := buckets[i].values[0]
		for v in buckets[i].values {
			if math.is_nan(v) {
				min_v = v
				max_v = v
				break
			}
			if v < min_v {
				min_v = v
			}
			if v > max_v {
				max_v = v
			}
		}
		if cnt == 1 {
			rep.summaries << MetricSummary{
				name:             clone_str(buckets[i].name)
				count:            1
				mean:             m_val
				min_val:          min_v
				max_val:          max_v
				uncertainty_kind: .unavailable_single_sample
				stddev_val:       0.0
				sem_val:          0.0
			}
		} else {
			mut var_failed := false
			var := numeric.variance(buckets[i].values, 1, spec.nan_pol) or {
				errors.destroy_error(err)
				var_failed = true
				0.0
			}
			if var_failed {
				if rep.stat == .succeeded {
					rep.stat = .failed
					if !has_failure {
						rep.fail_code = err_nan_or_inf
						rep.fail_cat = .invalid_input
						has_failure = true
					}
				}
				continue
			}
			sd := math.sqrt(var)
			sem := sd / math.sqrt(f64(cnt))
			rep.summaries << MetricSummary{
				name:             clone_str(buckets[i].name)
				count:            cnt
				mean:             m_val
				min_val:          min_v
				max_val:          max_v
				uncertainty_kind: .standard_error_mean
				stddev_val:       sd
				sem_val:          sem
			}
		}
	}

	rep.repro_dig = compute_repro_digest(rep)
	rep.rec_dig = compute_record_digest(rep)
	rep.initialized = true
	return rep
}

fn build_trial_spec_for_tuple(base_spec &ExperimentSpec, sweep &ParameterSweep, tuple_idx int) !ExperimentSpec {
	mut idxs := []int{len: sweep.owned_axes.len}
	defer {
		unsafe { idxs.free() }
	}
	mut rem := tuple_idx
	for i := sweep.owned_axes.len - 1; i >= 0; i-- {
		n := sweep.owned_axes[i].values.len
		idxs[i] = rem % n
		rem /= n
	}
	for a := 0; a < sweep.owned_axes.len; a++ {
		sweep.owned_axes[a].values[idxs[a]].validate(base_spec.nan_pol)!
	}

	mut out := ExperimentSpec{}
	out.exp_name = base_spec.exp_name.clone()
	out.exp_protocol = base_spec.exp_protocol.clone()
	out.exp_version = base_spec.exp_version.clone()
	out.env_lbl = base_spec.env_lbl.clone()
	out.pin = inspect.ToolchainPin{
		v_version:   base_spec.pin.v_version.clone()
		v_commit:    base_spec.pin.v_commit.clone()
		c_compiler:  base_spec.pin.c_compiler.clone()
		target_os:   base_spec.pin.target_os.clone()
		target_arch: base_spec.pin.target_arch.clone()
	}
	out.in_digest = base_spec.in_digest
	out.base_seed = base_spec.base_seed
	out.n_replicates = base_spec.n_replicates
	out.rep_fail_pol = base_spec.rep_fail_pol
	out.lim_metrics = base_spec.lim_metrics
	out.lim_artifacts = base_spec.lim_artifacts
	out.nan_pol = base_spec.nan_pol
	out.clk = base_spec.clk
	out.sorted_params = []Param{cap: base_spec.sorted_params.len + sweep.owned_axes.len}

	for p in base_spec.sorted_params {
		mut overridden := false
		for ax in sweep.owned_axes {
			if ax.name == p.name {
				overridden = true
				break
			}
		}
		if !overridden {
			out.sorted_params << clone_param(p)
		}
	}
	for a := 0; a < sweep.owned_axes.len; a++ {
		out.sorted_params << Param{
			name:  clone_str(sweep.owned_axes[a].name)
			value: clone_param_value(sweep.owned_axes[a].values[idxs[a]])
		}
	}
	sort_params_by_name(mut out.sorted_params)
	out.digest = compute_spec_digest(out)
	out.initialized = true
	return out
}

// run executes `spec` for `spec.replicates()` replicates using deterministic derived seeds
// and cooperative `ctx`, returning an owned RunReport recording metrics, artifacts, and failures.
pub fn run(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr) !RunReport {
	if spec == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment spec')
	}
	return run_single_trial(ctx, *spec, 0, runner, user_data)
}

// run_with_meters executes `spec` like `run` while recording trial/failure counts and
// elapsed duration into `em`.
pub fn run_with_meters(ctx &bctx.Context, spec &ExperimentSpec, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !RunReport {
	if spec == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment spec')
	}
	if !em.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment meters')
	}
	mut rep := run_single_trial(ctx, *spec, 0, runner, user_data)!
	em.record_trial(rep.stat, rep.elapsed) or {
		rep.destroy()
		return err
	}
	return rep
}

fn run_sweep_internal(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr, mut em ExperimentMeters, use_meters bool) !SweepReport {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
	}
	if base_spec == unsafe { nil } || !base_spec.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized base experiment spec')
	}
	if sweep == unsafe { nil } || !sweep.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized parameter sweep')
	}
	if runner == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil trial callback')
	}
	if use_meters && !em.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized experiment meters')
	}
	if base_spec.n_replicates > sweep.lims.max_replicates {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'base_spec replicates exceeds sweep max_replicates')
	}
	for ax in sweep.owned_axes {
		for v in ax.values {
			v.validate(base_spec.nan_pol)!
		}
	}

	mut sr := SweepReport{
		stat:      .succeeded
		n_planned: sweep.total_trials
		results:   []RunReport{cap: sweep.total_trials}
	}

	for pos := 0; pos < sweep.total_trials; pos++ {
		if _ := ctx.check() {
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			sr.stat = if code == bctx.err_deadline_exceeded {
				RunStatus.deadline_exceeded
			} else {
				RunStatus.canceled
			}
			break
		}
		tuple_idx := sweep.trial_order[pos]
		mut trial_spec := build_trial_spec_for_tuple(base_spec, sweep, tuple_idx) or {
			sr.destroy()
			return err
		}
		mut r := run_single_trial(ctx, trial_spec, u64(tuple_idx), runner, user_data) or {
			trial_spec.destroy()
			sr.destroy()
			return err
		}
		trial_spec.destroy()
		if use_meters {
			em.record_trial(r.stat, r.elapsed) or {
				r.destroy()
				sr.destroy()
				return err
			}
		}
		sr.results << r
		sr.n_executed++
		if r.stat == .succeeded {
			sr.n_succeeded++
		} else if r.stat == .failed {
			sr.n_failed++
			if sweep.fail_policy == .stop_on_first_failure {
				sr.stat = .failed
				break
			}
		} else {
			sr.stat = r.stat
			break
		}
	}

	if sr.stat == .succeeded && sr.n_failed > 0 {
		sr.stat = .failed
	}
	sr.sweep_dig = compute_sweep_repro_digest(sr)
	sr.initialized = true
	return sr
}

// run_sweep executes `sweep` over `base_spec` checking cooperative `ctx` and
// honoring `sweep.failure_policy()`.
pub fn run_sweep(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr) !SweepReport {
	mut dummy := ExperimentMeters{}
	return run_sweep_internal(ctx, base_spec, sweep, runner, user_data, mut dummy, false)
}

// run_sweep_with_meters executes `sweep` like `run_sweep` while recording telemetry into `em`.
pub fn run_sweep_with_meters(ctx &bctx.Context, base_spec &ExperimentSpec, sweep &ParameterSweep, runner TrialFn, user_data voidptr, mut em ExperimentMeters) !SweepReport {
	return run_sweep_internal(ctx, base_spec, sweep, runner, user_data, mut em, true)
}
