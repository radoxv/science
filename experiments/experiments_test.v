module experiments

import base.clock
import base.context as bctx
import base.errors
import inspect
import inspect.artifacts
import kernels.random
import math
import observe
import observe.meters

fn make_test_pin() inspect.ToolchainPin {
	return inspect.ToolchainPin{
		v_version:   '0.5.3'
		v_commit:    'c53fad065b549fcb50406f59aeea1b1c320541af'
		c_compiler:  'gcc'
		target_os:   'linux'
		target_arch: 'x86_64'
	}
}

fn make_test_spec(params []Param, reps int, rpol ReplicateFailurePolicy, clk observe.ClockRef) !ExperimentSpec {
	s := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	in_dig := inspect.sha256_bytes(in_bytes)
	cfg := ExperimentConfig{
		name:                     'ab'
		protocol:                 'c'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               reps
		replicate_failure_policy: rpol
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
		params:                   params
	}
	return new_experiment_spec(cfg)
}

fn trial_welford_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	samples := unsafe { &[]f64(user_data) }
	out.record_metric('loss', (*samples)[input.replicate_index])!
}

fn trial_mixed_fail_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	samples := unsafe { &[]f64(user_data) }
	if input.replicate_index == 1 {
		out.record_metric('loss', 999.0)!
		art_bytes := 'bad-replicate'.bytes()
		defer {
			unsafe { art_bytes.free() }
		}
		out.record_artifact_bytes('bad_art', 'trial', 'text/plain', art_bytes)!
		return errors.new_literal(err_invalid_param, .invalid_input, 'synthetic replicate failure')
	}
	idx := if input.replicate_index == 0 { 0 } else { input.replicate_index - 1 }
	out.record_metric('loss', (*samples)[idx])!
	good_bytes := 'ok'.bytes()
	defer {
		unsafe { good_bytes.free() }
	}
	out.record_artifact_bytes('good_art', 'trial', 'text/plain', good_bytes)!
}

fn trial_sweep_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	p_a := input.find_param('a') or {
		return errors.new_literal(err_invalid_param, .invalid_input, 'missing param a')
	}
	p_b := input.find_param('b') or {
		return errors.new_literal(err_invalid_param, .invalid_input, 'missing param b')
	}
	score := f64(p_a.value.int_val) * 10.0 + f64(p_b.value.int_val)
	out.record_metric('score', score)!
	out.record_metric('tuple', f64(input.trial_index))!
}

fn trial_sweep_fail_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.trial_index == 1 {
		return errors.new_literal(err_invalid_param, .invalid_input, 'trial 1 fails')
	}
	out.record_metric('ok', 1.0)!
}

fn trial_artifact_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = input
	_ = user_data
	out.record_metric('m', 1.0)!
	payload := 'hello'.bytes()
	defer {
		unsafe { payload.free() }
	}
	out.record_artifact_bytes('greeting', 'sim', 'text/plain', payload)!
}

fn make_test_redactor() !observe.Redactor {
	mut keys := ['secret', 'token']
	defer {
		unsafe { (&array(&keys)).free() }
	}
	mut subs := ['bearer ']
	defer {
		unsafe { (&array(&subs)).free() }
	}
	return observe.new_redactor(observe.RedactionConfig{
		policy:                     errors.RedactionPolicy{
			sensitive_keys: keys
			replacement:    '[REDACTED]'
		}
		sensitive_value_substrings: subs
		max_key_bytes:              64
		max_value_bytes:            64
		max_input_bytes:            128
		value_overflow:             .reject
	})
}

fn test_experiments_config_validation_and_zero_values() {
	ecfg := ExperimentConfig{}
	if _ := ecfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	scfg := SweepConfig{}
	if _ := scfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_spec := ExperimentSpec{}
	assert !zero_spec.is_valid()
	assert zero_spec.name() == ''
	assert zero_spec.param_at(0) == none
	zero_spec.destroy()
	mut zero_res := RunReport{}
	assert !zero_res.is_valid()
	assert zero_res.metric_at(0) == none
	assert zero_res.artifact_at(0) == none
	zero_res.destroy()
	mut zero_sweep := SweepReport{}
	assert !zero_sweep.is_valid()
	assert zero_sweep.result_at(0) == none
	zero_sweep.destroy()
}

fn test_spec_digest_golden_canonical_and_boundary() ! {
	clk := observe.system_clock_ref(.system_utc)!
	params1 := [param_float('alpha', 0.5), param_int('k', 3)]
	params2 := [param_int('k', 3), param_float('alpha', 0.5)]
	defer {
		unsafe {
			params1.free()
			params2.free()
		}
	}
	mut s1 := make_test_spec(params1, 2, .stop_on_first_failure, clk)!
	mut s2 := make_test_spec(params2, 2, .stop_on_first_failure, clk)!
	defer {
		s1.destroy()
		s2.destroy()
	}
	h1 := s1.spec_digest().hex()!
	h2 := s2.spec_digest().hex()!
	defer {
		unsafe {
			h1.free()
			h2.free()
		}
	}
	assert h1 == '0551255da2db00df6f8bb1c98d2028c064d4ffe72ea0bca338016a22397c27f9'
	assert h1 == h2

	// Boundary shift: name='a', protocol='bc'
	s_seed := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	mut s_shift := new_experiment_spec(ExperimentConfig{
		name:                     'a'
		protocol:                 'bc'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s_seed
		replicates:               2
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
		params:                   params1
	})!
	defer {
		s_shift.destroy()
	}
	h_shift := s_shift.spec_digest().hex()!
	defer {
		unsafe { h_shift.free() }
	}
	assert h_shift == '6402b0a2341018fa8bb850aca7e34b32c4ba552b0f9dcaeea1126215791087d6'

	// Check -0.0 normalization
	p_pos0 := [param_float('z', 0.0)]
	p_neg0 := [param_float('z', -0.0)]
	defer {
		unsafe {
			p_pos0.free()
			p_neg0.free()
		}
	}
	mut sz1 := make_test_spec(p_pos0, 1, .stop_on_first_failure, clk)!
	mut sz2 := make_test_spec(p_neg0, 1, .stop_on_first_failure, clk)!
	defer {
		sz1.destroy()
		sz2.destroy()
	}
	assert sz1.spec_digest().equal(sz2.spec_digest())

	// param_at and find_param
	assert s1.param_count() == 2
	p0 := s1.param_at(0) or {
		assert false
		Param{}
	}
	assert p0.name == 'alpha'
	p1 := s1.find_param('k') or {
		assert false
		Param{}
	}
	assert p1.value.int_val == 3
	assert s1.param_at(2) == none
}

fn test_seed_derive_golden_and_rng() ! {
	base := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	assert base.version_tag() == 'pcg32_v1'
	d := base.derive(1, 2)!
	assert d.raw_seed().lo == u64(0x54f9f1596b54c371)
	assert d.raw_seed().hi == u64(0x6958bb182cb2c534)
	mut r1 := d.new_rng()!
	mut r2 := d.new_rng()!
	assert r1.next_u64()! == r2.next_u64()!

	xseed := new_seed(random.seed_from_u64(99), .xoshiro256ss_v1)!
	assert xseed.version_tag() == 'xoshiro256ss_v1'
	dx := xseed.derive(0, 1)!
	assert dx.algorithm() == .xoshiro256ss_v1
}

fn test_heap_string_deep_clone_and_artifact_inspect_ref() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut h_name := 'exp_heap'.clone()
	mut h_pval := 'val_heap'.clone()
	mut h_aname := 'art_heap'.clone()
	mut h_orig := 'orig_heap'.clone()
	mut h_media := 'text/plain'.clone()
	in_bytes := 'data'.bytes()
	params := [param_str('mode', h_pval)]
	defer {
		unsafe {
			in_bytes.free()
			params.free()
		}
	}
	s_seed := new_seed(random.seed_from_u64(7), .pcg32_v1)!
	mut spec := new_experiment_spec(ExperimentConfig{
		name:                     h_name
		protocol:                 'p1'
		version:                  '1.0.0'
		env_label:                'local'
		toolchain:                make_test_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s_seed
		replicates:               1
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              2
		max_artifacts:            2
		nan_policy:               .reject
		clock:                    clk
		params:                   params
	})!
	defer {
		spec.destroy()
	}

	payload := 'hello'.bytes()
	defer {
		unsafe { payload.free() }
	}
	mut art := new_artifact_from_bytes(h_aname, h_orig, h_media, payload)!
	defer {
		art.destroy()
	}

	// Free caller heap strings immediately to prove deep-clone ownership.
	unsafe {
		h_name.free()
		h_pval.free()
		h_aname.free()
		h_orig.free()
		h_media.free()
	}

	assert spec.name() == 'exp_heap'
	pm := spec.find_param('mode') or {
		assert false
		Param{}
	}
	assert pm.value.str_val == 'val_heap'
	assert art.name() == 'art_heap'
	assert art.origin() == 'orig_heap'
	assert art.media_type() == 'text/plain'
	assert art.byte_len() == 5
	art_hex := art.digest().hex()!
	defer {
		unsafe { art_hex.free() }
	}
	assert art_hex == '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'

	mut aref := artifacts.ArtifactRef{}
	art.to_inspect_ref_into(mut aref, '1.0.0', 'mem://art_heap')!
	assert aref.name == 'art_heap'
	assert aref.byte_len == 5
}

fn test_run_replicates_welford_and_single_sample_none() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec1 := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		spec1.destroy()
	}
	samples := [1.0, 2.0, 3.0]
	defer {
		unsafe { samples.free() }
	}
	mut rep1 := run(&ctx, &spec1, trial_welford_cb, unsafe { voidptr(&samples) })!
	defer {
		rep1.destroy()
	}
	assert rep1.status() == .succeeded
	assert rep1.replicates_attempted() == 1
	assert rep1.replicates_succeeded() == 1
	assert rep1.replicates_failed() == 0
	m1 := rep1.metric_at(0) or {
		assert false
		MetricSummary{}
	}
	assert m1.uncertainty_kind == .unavailable_single_sample
	assert m1.stddev() == none
	assert m1.sem() == none

	mut spec3 := make_test_spec(params, 3, .stop_on_first_failure, clk)!
	defer {
		spec3.destroy()
	}
	mut rep3 := run(&ctx, &spec3, trial_welford_cb, unsafe { voidptr(&samples) })!
	defer {
		rep3.destroy()
	}
	assert rep3.status() == .succeeded
	m3 := rep3.find_metric('loss') or {
		assert false
		MetricSummary{}
	}
	assert m3.count == 3
	assert m3.uncertainty_kind == .standard_error_mean
	assert math.abs(m3.mean - 2.0) < 1e-12
	sd := m3.stddev() or {
		assert false
		0.0
	}
	assert math.abs(sd - 1.0) < 1e-12
	assert math.abs(m3.min_val - 1.0) < 1e-12
	assert math.abs(m3.max_val - 3.0) < 1e-12

	// Also verify artifact_at on stack RunReport under LSan
	mut rep_art := run(&ctx, &spec1, trial_artifact_cb, unsafe { nil })!
	defer {
		rep_art.destroy()
	}
	assert rep_art.artifact_count() == 1
	av := rep_art.artifact_at(0) or {
		assert false
		ArtifactView{}
	}
	assert av.name == 'greeting'
	mut aref := artifacts.ArtifactRef{}
	av.to_inspect_ref_into(mut aref, '0.1.0', 'mem://greeting')!
	assert aref.byte_len == 5
}

fn test_run_mixed_failure_discards_failed_replicate_outputs() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	samples := [1.0, 2.0, 3.0]
	defer {
		unsafe { samples.free() }
	}

	mut spec_cont := make_test_spec(params, 4, .continue_and_record, clk)!
	defer {
		spec_cont.destroy()
	}
	mut rep := run(&ctx, &spec_cont, trial_mixed_fail_cb, unsafe { voidptr(&samples) })!
	defer {
		rep.destroy()
	}
	assert rep.status() == .failed
	assert rep.failure_code() == err_invalid_param
	assert rep.failure_category() == .invalid_input
	assert rep.replicates_attempted() == 4
	assert rep.replicates_succeeded() == 3
	assert rep.replicates_failed() == 1
	// Only 3 good artifacts (replicate 1's bad_art was discarded)
	assert rep.artifact_count() == 3
	for i := 0; i < rep.artifact_count(); i++ {
		av := rep.artifact_at(i) or {
			assert false
			ArtifactView{}
		}
		assert av.name == 'good_art'
	}
	m := rep.metric_at(0) or {
		assert false
		MetricSummary{}
	}
	assert m.count == 3
	assert math.abs(m.mean - 2.0) < 1e-12

	mut spec_stop := make_test_spec(params, 4, .stop_on_first_failure, clk)!
	defer {
		spec_stop.destroy()
	}
	mut rep_stop := run(&ctx, &spec_stop, trial_mixed_fail_cb, unsafe { voidptr(&samples) })!
	defer {
		rep_stop.destroy()
	}
	assert rep_stop.status() == .failed
	assert rep_stop.replicates_attempted() == 2
	assert rep_stop.replicates_succeeded() == 1
	assert rep_stop.replicates_failed() == 1
}

fn test_sweep_lexicographic_shuffled_and_failure_policies() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut base := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		base.destroy()
	}
	ax_a_vals := [value_int(1), value_int(2)]
	ax_b_vals := [value_int(10), value_int(20), value_int(30)]
	axes := [
		ParameterAxis{
			name:   'a'
			values: ax_a_vals
		},
		ParameterAxis{
			name:   'b'
			values: ax_b_vals
		},
	]
	defer {
		unsafe {
			ax_a_vals.free()
			ax_b_vals.free()
			axes.free()
		}
	}
	lims := SweepLimits{
		max_trials:          16
		max_axes:            4
		max_values_per_axis: 8
		max_replicates:      4
	}
	mut sw_lex := new_parameter_sweep(SweepConfig{
		axes:           axes
		order:          .lexicographic
		failure_policy: .continue_and_record
		limits:         lims
		nan_policy:     .reject
	})!
	defer {
		sw_lex.destroy()
	}
	shuf_seed := new_seed(random.seed_from_u64(1234), .pcg32_v1)!
	mut sw_shuf := new_parameter_sweep(SweepConfig{
		axes:           axes
		order:          .shuffled_deterministic
		shuffle_seed:   shuf_seed
		failure_policy: .continue_and_record
		limits:         lims
		nan_policy:     .reject
	})!
	defer {
		sw_shuf.destroy()
	}
	mut sr_lex := run_sweep(&ctx, &base, &sw_lex, trial_sweep_cb, unsafe { nil })!
	mut sr_shuf := run_sweep(&ctx, &base, &sw_shuf, trial_sweep_cb, unsafe { nil })!
	defer {
		sr_lex.destroy()
		sr_shuf.destroy()
	}
	assert sr_lex.status() == .succeeded
	assert sr_shuf.status() == .succeeded
	assert sr_lex.executed_trials() == 6
	assert sr_shuf.executed_trials() == 6

	for pos := 0; pos < 6; pos++ {
		r_shuf := sr_shuf.result_at(pos) or {
			assert false
			&RunReport(unsafe { nil })
		}
		tidx := int(r_shuf.trial_index())
		r_lex := sr_lex.result_at(tidx) or {
			assert false
			&RunReport(unsafe { nil })
		}
		ms := r_shuf.find_metric('score') or {
			assert false
			MetricSummary{}
		}
		ml := r_lex.find_metric('score') or {
			assert false
			MetricSummary{}
		}
		assert ms.mean == ml.mean
	}

	// Failure policies
	mut sw_stop := new_parameter_sweep(SweepConfig{
		axes:           axes
		order:          .lexicographic
		failure_policy: .stop_on_first_failure
		limits:         lims
		nan_policy:     .reject
	})!
	defer {
		sw_stop.destroy()
	}
	mut sr_stop := run_sweep(&ctx, &base, &sw_stop, trial_sweep_fail_cb, unsafe { nil })!
	mut sr_cont := run_sweep(&ctx, &base, &sw_lex, trial_sweep_fail_cb, unsafe { nil })!
	defer {
		sr_stop.destroy()
		sr_cont.destroy()
	}
	assert sr_stop.status() == .failed
	assert sr_stop.executed_trials() == 2
	assert sr_stop.succeeded_trials() == 1
	assert sr_stop.failed_trials() == 1

	assert sr_cont.status() == .failed
	assert sr_cont.executed_trials() == 6
	assert sr_cont.succeeded_trials() == 5
	assert sr_cont.failed_trials() == 1
}

fn test_repro_digest_wall_clock_invariance() ! {
	t1 := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
	t2 := clock.new_timestamp(1_700_000_500, 123, 0, .utc_z, 3, .manual)!
	mut mc := clock.new_manual_clock(t1, 1000)!
	defer {
		mc.destroy()
	}
	clk := observe.manual_clock_ref(mc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}
	mut r1 := run(&ctx, &spec, trial_artifact_cb, unsafe { nil })!
	defer {
		r1.destroy()
	}
	mc.set_wall(t2)!
	mc.advance(5_000_000)!
	mut r2 := run(&ctx, &spec, trial_artifact_cb, unsafe { nil })!
	defer {
		r2.destroy()
	}
	assert r1.repro_digest().equal(r2.repro_digest())
	assert !r1.record_digest().equal(r2.record_digest())
}

fn test_observe_meters_and_shared_handles() ! {
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut reg := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      32
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 32
		max_histogram_buckets: 16
		overflow_policy:       .reject
		redactor:              red_ref
	})!
	defer {
		reg.destroy()
	}

	mut em := new_experiment_meters(reg)!
	defer {
		em.destroy()
	}
	mut em_shared := new_experiment_meters_from_handles(reg, em.trials_total, em.failures_total,
		em.duration_ms)!
	defer {
		em_shared.destroy()
	}

	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}

	mut r1 := run_with_meters(&ctx, &spec, trial_artifact_cb, unsafe { nil }, mut em)!
	defer {
		r1.destroy()
	}
	samples := [1.0]
	defer {
		unsafe { samples.free() }
	}
	mut spec_fail := make_test_spec(params, 2, .stop_on_first_failure, clk)!
	defer {
		spec_fail.destroy()
	}
	mut r2 := run_with_meters(&ctx, &spec_fail, trial_mixed_fail_cb, unsafe { voidptr(&samples) }, mut
		em_shared)!
	defer {
		r2.destroy()
	}

	mut snap := reg.snapshot()!
	defer {
		snap.destroy()
	}
	assert snap.metrics.len == 3
	assert reg.stats().total_observations == 5
}

fn test_cooperative_cancellation_and_deadline() ! {
	t1 := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(t1, 1000)!
	defer {
		mc.destroy()
	}
	mono := mc.monotonic_source()!
	clk := observe.manual_clock_ref(mc)!
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 2, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}

	mut root_c := bctx.background_with_clock(mono)!
	mut c_ctx, mut cancel := bctx.with_cancel_bounded(mut root_c, 4, 4)!
	defer {
		cancel.close()
		c_ctx.destroy()
	}
	cancel.cancel()
	mut r_c := run(&c_ctx, &spec, trial_artifact_cb, unsafe { nil })!
	defer {
		r_c.destroy()
	}
	assert r_c.status() == .canceled

	mut d_ctx, mut d_cancel := bctx.with_deadline_bounded(mut root_c, 1500, 4, 4)!
	defer {
		d_cancel.close()
		d_ctx.destroy()
	}
	mc.advance(1000)!
	mut r_d := run(&d_ctx, &spec, trial_artifact_cb, unsafe { nil })!
	defer {
		r_d.destroy()
	}
	assert r_d.status() == .deadline_exceeded
}

fn test_negative_boundaries_and_limits() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}

	if mut r := run(&ctx, &spec, unsafe { TrialFn(nil) }, unsafe { nil }) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nil_callback
		errors.destroy_error(err)
	}

	zero_spec := ExperimentSpec{}
	if mut r := run(&ctx, &zero_spec, trial_artifact_cb, unsafe { nil }) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	// NaN param rejected
	bad_params := [param_float('x', math.nan())]
	defer {
		unsafe { bad_params.free() }
	}
	if mut s := make_test_spec(bad_params, 1, .stop_on_first_failure, clk) {
		s.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn trial_dup_metric_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = input
	dup_err := unsafe { &int(user_data) }
	out.record_metric('loss', 1.5)!
	if _ := out.record_metric('loss', 2.5) {
		assert false
	} else {
		unsafe {
			*dup_err = errors.code_of(err)
		}
		errors.destroy_error(err)
	}
}

fn test_duplicate_metric_within_replicate_rejected() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}
	mut dup_err := 0
	mut rep := run(&ctx, &spec, trial_dup_metric_cb, unsafe { voidptr(&dup_err) })!
	defer {
		rep.destroy()
	}
	assert dup_err == err_duplicate_param
	assert rep.status() == .succeeded
	m := rep.metric_at(0) or { return error('missing loss metric') }
	assert m.count == 1
	assert m.mean == 1.5
	assert m.uncertainty_kind == .unavailable_single_sample
	assert m.stddev() == none
	assert m.sem() == none
}

fn trial_overflow_agg_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.trial_index == 0 {
		val := if input.replicate_index == 0 { 1e308 } else { -1e308 }
		out.record_metric('loss', val)!
	} else {
		out.record_metric('loss', 1.0)!
	}
}

fn test_overflowing_metric_aggregation_translates_error_and_continues_sweep() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut spec := make_test_spec(params, 2, .stop_on_first_failure, clk)!
	defer {
		spec.destroy()
	}

	mut rep := run(&ctx, &spec, trial_overflow_agg_cb, unsafe { nil })!
	defer {
		rep.destroy()
	}
	assert rep.status() == .failed
	assert rep.failure_code() == err_nan_or_inf
	assert rep.failure_category() == .invalid_input

	ax_vals := [value_int(1), value_int(2)]
	axes := [ParameterAxis{
		name:   'a'
		values: ax_vals
	}]
	defer {
		unsafe {
			ax_vals.free()
			axes.free()
		}
	}
	mut sw := new_parameter_sweep(SweepConfig{
		axes:           axes
		order:          .lexicographic
		failure_policy: .continue_and_record
		limits:         SweepLimits{
			max_trials:          4
			max_axes:            2
			max_values_per_axis: 4
			max_replicates:      4
		}
		nan_policy:     .reject
	})!
	defer {
		sw.destroy()
	}
	mut sr := run_sweep(&ctx, &spec, &sw, trial_overflow_agg_cb, unsafe { nil })!
	defer {
		sr.destroy()
	}
	assert sr.executed_trials() == 2
	assert sr.failed_trials() == 1
	assert sr.succeeded_trials() == 1
	r0 := sr.result_at(0) or { return error('missing trial 0') }
	assert r0.status() == .failed
	assert r0.failure_code() == err_nan_or_inf
	r1 := sr.result_at(1) or { return error('missing trial 1') }
	assert r1.status() == .succeeded
}

fn test_u32_canonical_bounds_reject_overflow() ! {
	clk := observe.system_clock_ref(.system_utc)!
	s := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	cfg := ExperimentConfig{
		name:                     'ab'
		protocol:                 'c'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s
		replicates:               1
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              int(i64(4294967297))
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
	}
	if mut spec := new_experiment_spec(cfg) {
		spec.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn trial_count_invocations_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = input
	cnt := unsafe { &int(user_data) }
	unsafe {
		*cnt = *cnt + 1
	}
	out.record_metric('ok', 1.0)!
}

fn test_propagate_nan_sweep_rejected_against_reject_spec() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	params := []Param{}
	defer {
		unsafe { params.free() }
	}
	mut base_spec := make_test_spec(params, 1, .stop_on_first_failure, clk)!
	defer {
		base_spec.destroy()
	}
	ax_vals := [value_float(1.0), value_float(math.nan())]
	axes := [ParameterAxis{
		name:   'x'
		values: ax_vals
	}]
	defer {
		unsafe {
			ax_vals.free()
			axes.free()
		}
	}
	mut sw := new_parameter_sweep(SweepConfig{
		axes:           axes
		order:          .lexicographic
		failure_policy: .continue_and_record
		limits:         SweepLimits{
			max_trials:          4
			max_axes:            2
			max_values_per_axis: 4
			max_replicates:      4
		}
		nan_policy:     .propagate
	})!
	defer {
		sw.destroy()
	}
	mut calls := 0
	if mut sr := run_sweep(&ctx, &base_spec, &sw, trial_count_invocations_cb, unsafe { voidptr(&calls) }) {
		sr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert calls == 0
}

fn test_duplicate_experiment_meters_leaves_snapshot_unchanged() ! {
	mut red := make_test_redactor()!
	defer {
		red.destroy()
	}
	red_ref := red.ref()!
	mut reg := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      32
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 32
		max_histogram_buckets: 16
		overflow_policy:       .reject
		redactor:              red_ref
	})!
	defer {
		reg.destroy()
	}
	mut em := new_experiment_meters(reg)!
	defer {
		em.destroy()
	}
	mut snap_before := reg.snapshot()!
	defer {
		snap_before.destroy()
	}
	if mut em_dup := new_experiment_meters(reg) {
		em_dup.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_param
		errors.destroy_error(err)
	}
	mut snap_after := reg.snapshot()!
	defer {
		snap_after.destroy()
	}
	assert snap_after.metrics.len == snap_before.metrics.len
}

fn trial_nan_second_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.replicate_index == 0 {
		out.record_metric('x', 1.0)!
	} else {
		out.record_metric('x', math.nan())!
	}
}

fn trial_nan_first_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.replicate_index == 0 {
		out.record_metric('x', math.nan())!
	} else {
		out.record_metric('x', 1.0)!
	}
}

struct CancelAfterTwoState {
mut:
	handle &bctx.Cancel = unsafe { nil }
}

fn trial_overflow_var_then_cancel_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	mut st := unsafe { &CancelAfterTwoState(user_data) }
	if input.replicate_index == 0 {
		out.record_metric('big', 1e200)!
	} else if input.replicate_index == 1 {
		out.record_metric('big', -1e200)!
	} else {
		st.handle.cancel()
		ctx.check()!
	}
}

fn trial_cancel_on_second_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	mut st := unsafe { &CancelAfterTwoState(user_data) }
	if input.replicate_index == 0 {
		out.record_metric('a', 1.0)!
	} else {
		out.record_metric('b', 2.0)!
		st.handle.cancel()
	}
}

fn trial_cancel_on_artifact_limit_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	mut st := unsafe { &CancelAfterTwoState(user_data) }
	payload := [u8(1), 2, 3]
	defer {
		unsafe { payload.free() }
	}
	out.record_artifact_bytes('art.bin', 'test', 'application/octet-stream', payload)!
	if input.replicate_index == 1 {
		st.handle.cancel()
	}
}

fn test_hardening_propagate_nan_min_max_order_invariant() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	s := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	in_dig := inspect.sha256_bytes(in_bytes)
	mut spec_prop := new_experiment_spec(ExperimentConfig{
		name:                     'nan-min-max'
		protocol:                 'v1'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               2
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .propagate
		clock:                    clk
	})!
	defer {
		spec_prop.destroy()
	}
	mut r_second := run(&bg, &spec_prop, trial_nan_second_cb, unsafe { nil })!
	defer {
		r_second.destroy()
	}
	mut r_first := run(&bg, &spec_prop, trial_nan_first_cb, unsafe { nil })!
	defer {
		r_first.destroy()
	}
	m_second := r_second.find_metric('x') or { return error('missing metric x') }
	m_first := r_first.find_metric('x') or { return error('missing metric x') }
	assert math.is_nan(m_second.min_val) && math.is_nan(m_second.max_val)
	assert math.is_nan(m_first.min_val) && math.is_nan(m_first.max_val)
}

fn test_hardening_cancel_status_preserved_on_variance_overflow() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	s := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	in_dig := inspect.sha256_bytes(in_bytes)

	// Canceled status must not be overwritten to .failed when partial replicates trigger
	// Welford variance overflow during summary aggregation.
	mut spec_cancel := new_experiment_spec(ExperimentConfig{
		name:                     'cancel-var-ovf'
		protocol:                 'v1'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               3
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
	})!
	defer {
		spec_cancel.destroy()
	}
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2)!
	defer {
		ch.close()
		cctx.destroy()
	}
	mut st := CancelAfterTwoState{
		handle: &ch
	}
	mut r_cancel := run(&cctx, &spec_cancel, trial_overflow_var_then_cancel_cb, unsafe { voidptr(&st) })!
	defer {
		r_cancel.destroy()
	}
	assert r_cancel.status() == .canceled
	assert r_cancel.replicates_attempted() == 3
	assert r_cancel.replicates_succeeded() == 2
	assert r_cancel.replicates_failed() == 0
	assert r_cancel.failure_code() == 0
}

fn trial_plain_fail_then_overflow_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.replicate_index == 0 {
		return error('plain failure')
	}
	if input.replicate_index == 1 {
		out.record_metric('big', 1e200)!
	} else {
		out.record_metric('big', -1e200)!
	}
}

fn trial_cancel_and_return_ctx_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = input
	_ = out
	mut st := unsafe { &CancelAfterTwoState(user_data) }
	st.handle.cancel()
	ctx.check()!
}

fn test_hardening_final_replicate_cancel_provenance_and_foreign_meters() ! {
	clk := observe.system_clock_ref(.system_utc)!
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	s := new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	in_dig := inspect.sha256_bytes(in_bytes)

	// H4 & H2: canceling during FINAL replicate that also triggers aggregate max_metrics limit
	// must report .canceled (not .failed) under both failure policies, and count attempted == 2.
	mut spec_two := new_experiment_spec(ExperimentConfig{
		name:                     'final-rep-cancel'
		protocol:                 'v1'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               2
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              1
		max_artifacts:            1
		nan_policy:               .reject
		clock:                    clk
	})!
	defer {
		spec_two.destroy()
	}
	mut cctx2, mut ch2 := bctx.with_cancel_bounded(mut bg, 2, 2)!
	defer {
		ch2.close()
		cctx2.destroy()
	}
	mut st2 := CancelAfterTwoState{
		handle: &ch2
	}
	mut r_final := run(&cctx2, &spec_two, trial_cancel_on_second_cb, unsafe { voidptr(&st2) })!
	defer {
		r_final.destroy()
	}
	assert r_final.status() == .canceled
	assert r_final.replicates_attempted() == 2
	assert r_final.replicates_succeeded() == 1
	assert r_final.replicates_failed() == 0
	assert r_final.failure_code() == 0

	// H2: same with .continue_and_record and aggregate max_artifacts exhaustion.
	mut spec_two_cont := new_experiment_spec(ExperimentConfig{
		name:                     'final-rep-cancel-art'
		protocol:                 'v1'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               2
		replicate_failure_policy: .continue_and_record
		max_metrics:              1
		max_artifacts:            1
		nan_policy:               .reject
		clock:                    clk
	})!
	defer {
		spec_two_cont.destroy()
	}
	mut cctx2b, mut ch2b := bctx.with_cancel_bounded(mut bg, 2, 2)!
	defer {
		ch2b.close()
		cctx2b.destroy()
	}
	mut st2b := CancelAfterTwoState{
		handle: &ch2b
	}
	mut r_art_can := run(&cctx2b, &spec_two_cont, trial_cancel_on_artifact_limit_cb, unsafe { voidptr(&st2b) })!
	defer {
		r_art_can.destroy()
	}
	assert r_art_can.status() == .canceled
	assert r_art_can.replicates_attempted() == 2
	assert r_art_can.replicates_succeeded() == 1
	assert r_art_can.replicates_failed() == 0
	assert r_art_can.failure_code() == 0

	// H4 & M1: callback returning ctx.check()! after cancel reports .canceled AND attempted == 1.
	mut cctx3, mut ch3 := bctx.with_cancel_bounded(mut bg, 2, 2)!
	defer {
		ch3.close()
		cctx3.destroy()
	}
	mut st3 := CancelAfterTwoState{
		handle: &ch3
	}
	mut r_cb_can := run(&cctx3, &spec_two, trial_cancel_and_return_ctx_cb, unsafe { voidptr(&st3) })!
	defer {
		r_cb_can.destroy()
	}
	assert r_cb_can.status() == .canceled
	assert r_cb_can.replicates_attempted() == 1
	assert r_cb_can.replicates_succeeded() == 0
	assert r_cb_can.replicates_failed() == 0

	// M6: first replicate plain error('plain failure') (code 0, category .unknown) must not be
	// overwritten by subsequent variance overflow during summary aggregation.
	mut spec_prov := new_experiment_spec(ExperimentConfig{
		name:                     'prov-preserve'
		protocol:                 'v1'
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                make_test_pin()
		input_digest:             in_dig
		seed:                     s
		replicates:               3
		replicate_failure_policy: .continue_and_record
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
	})!
	defer {
		spec_prov.destroy()
	}
	mut r_prov := run(&bg, &spec_prov, trial_plain_fail_then_overflow_cb, unsafe { nil })!
	defer {
		r_prov.destroy()
	}
	assert r_prov.status() == .failed
	assert r_prov.replicates_failed() == 1
	assert r_prov.failure_code() == 0
	assert r_prov.failure_category() == .unknown

	// M7: foreign registry handles rejected atomically in new_experiment_meters_from_handles,
	// and histogram bucket cap failure leaves registry completely unmutated.
	mut red1 := make_test_redactor()!
	defer {
		red1.destroy()
	}
	mut red2 := make_test_redactor()!
	defer {
		red2.destroy()
	}
	mut reg1 := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      32
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 32
		max_histogram_buckets: 16
		overflow_policy:       .reject
		redactor:              red1.ref()!
	})!
	defer {
		reg1.destroy()
	}
	mut reg2 := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      32
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 32
		max_histogram_buckets: 16
		overflow_policy:       .reject
		redactor:              red2.ref()!
	})!
	defer {
		reg2.destroy()
	}
	t_h1 := reg1.register_counter('t1', '1', 'trials')!
	f_h1 := reg1.register_counter('f1', '1', 'fails')!
	hbounds := [1.0, 10.0]
	defer {
		unsafe { hbounds.free() }
	}
	d_h2 := reg2.register_histogram('d2', 'ms', 'dur', hbounds)!
	if mut em_bad := new_experiment_meters_from_handles(reg1, t_h1, f_h1, d_h2) {
		em_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	mut snap1 := reg1.snapshot()!
	defer {
		snap1.destroy()
	}
	assert snap1.metrics.len == 2
	assert snap1.metrics[0].series.len == 0 && snap1.metrics[1].series.len == 0

	mut red3 := make_test_redactor()!
	defer {
		red3.destroy()
	}
	mut reg_small_hist := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      32
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 32
		max_histogram_buckets: 2
		overflow_policy:       .reject
		redactor:              red3.ref()!
	})!
	defer {
		reg_small_hist.destroy()
	}
	if mut em_sh := new_experiment_meters(reg_small_hist) {
		em_sh.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut snap_sh := reg_small_hist.snapshot()!
	defer {
		snap_sh.destroy()
	}
	assert snap_sh.metrics.len == 0

	// Rev L2: closed registry is rejected cleanly in new_experiment_meters_from_handles.
	d_h1 := reg1.register_histogram('d1', 'ms', 'dur', hbounds)!
	reg1.close()
	if mut em_cl := new_experiment_meters_from_handles(reg1, t_h1, f_h1, d_h1) {
		em_cl.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}
