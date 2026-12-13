module main

import base.clock
import base.context as bctx
import base.errors
import drift_v
import inspect
import inspect.artifacts
import kernels.random
import math
import observe
import observe.meters
import science.experiments
import x.json2

fn decode_f64_list_exp(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn drift_make_pin() inspect.ToolchainPin {
	return inspect.ToolchainPin{
		v_version:   '0.5.3'
		v_commit:    'c53fad065b549fcb50406f59aeea1b1c320541af'
		c_compiler:  'gcc'
		target_os:   'linux'
		target_arch: 'x86_64'
	}
}

fn drift_make_spec(name string, protocol string, params []experiments.Param, reps int, rpol experiments.ReplicateFailurePolicy, clk observe.ClockRef) !experiments.ExperimentSpec {
	s := experiments.new_seed(random.seed_from_u64(42), .pcg32_v1)!
	in_bytes := 'in'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	return experiments.new_experiment_spec(experiments.ExperimentConfig{
		name:                     name
		protocol:                 protocol
		version:                  '0.1.0'
		env_label:                'ci'
		toolchain:                drift_make_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s
		replicates:               reps
		replicate_failure_policy: rpol
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
		params:                   params
	})
}

fn drift_welford_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	samples := unsafe { &[]f64(user_data) }
	out.record_metric('loss', (*samples)[input.replicate_index])!
}

fn drift_mixed_fail_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	samples := unsafe { &[]f64(user_data) }
	if input.replicate_index == 1 {
		out.record_metric('loss', 999.0)!
		bad_b := 'bad'.bytes()
		defer {
			unsafe { bad_b.free() }
		}
		out.record_artifact_bytes('bad_art', 'sim', 'text/plain', bad_b)!
		return errors.new_literal(experiments.err_invalid_param, .invalid_input, 'rep 1 fail')
	}
	idx := if input.replicate_index == 0 { 0 } else { input.replicate_index - 1 }
	out.record_metric('loss', (*samples)[idx])!
	ok_b := 'ok'.bytes()
	defer {
		unsafe { ok_b.free() }
	}
	out.record_artifact_bytes('ok_art', 'sim', 'text/plain', ok_b)!
}

fn drift_rep0_fail_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = input
	_ = out
	_ = user_data
	return errors.new_literal(experiments.err_invalid_param, .invalid_input, 'rep 0 fail')
}

fn drift_sweep_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	pa := input.find_param('a') or {
		return errors.new_literal(experiments.err_invalid_param, .invalid_input, 'missing a')
	}
	pb := input.find_param('b') or {
		return errors.new_literal(experiments.err_invalid_param, .invalid_input, 'missing b')
	}
	out.record_metric('score', f64(pa.value.int_val) * 10.0 + f64(pb.value.int_val))!
}

fn drift_sweep_fail_trial1_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	if input.trial_index == 1 {
		return errors.new_literal(experiments.err_invalid_param, .invalid_input, 'trial 1 fails')
	}
	out.record_metric('ok', 1.0)!
}

fn drift_simple_cb(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = input
	_ = user_data
	out.record_metric('m', 1.0)!
}

fn drift_make_redactor() !observe.Redactor {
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

fn run_experiments_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut float_out := 0.0
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
		}
	}

	match op {
		'spec_digest_golden' {
			clk := observe.system_clock_ref(.system_utc)!
			p1 := [experiments.param_float('alpha', 0.5), experiments.param_int('k', 3)]
			p2 := [experiments.param_int('k', 3), experiments.param_float('alpha', 0.5)]
			defer {
				unsafe {
					p1.free()
					p2.free()
				}
			}
			mut s1 := drift_make_spec('ab', 'c', p1, 2, .stop_on_first_failure, clk)!
			mut s2 := drift_make_spec('ab', 'c', p2, 2, .stop_on_first_failure, clk)!
			mut s_shift := drift_make_spec('a', 'bc', p1, 2, .stop_on_first_failure, clk)!
			defer {
				s1.destroy()
				s2.destroy()
				s_shift.destroy()
			}
			h1 := s1.spec_digest().hex()!
			hs := s_shift.spec_digest().hex()!
			perm_eq := s1.spec_digest().equal(s2.spec_digest())
			text_out = 'base=${h1}|perm_eq=${perm_eq}|shift=${hs}'
			unsafe {
				h1.free()
				hs.free()
			}
		}
		'seed_reproducible_golden' {
			seed_in := u64(ctx.when_int(case_id, 'int_input')!)
			t_idx := u64(ctx.when_int(case_id, 'int_arg')!)
			r_idx := u64(ctx.when_int(case_id, 'int_limit')!)
			s1 := experiments.new_seed(random.seed_from_u64(seed_in), .pcg32_v1)!
			s2 := experiments.new_seed(random.seed_from_u64(seed_in), .xoshiro256ss_v1)!
			d := s1.derive(t_idx, r_idx)!
			raw := d.raw_seed()
			text_out = '${s1.version_tag()}|${s2.version_tag()}|derived=${raw.lo:016x}:${raw.hi:016x}'
		}
		'run_replicates_stats' {
			samples := decode_f64_list_exp(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			clk := observe.system_clock_ref(.system_utc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut spec1 := drift_make_spec('stat1', 'p', params, 1, .stop_on_first_failure, clk)!
			mut spec3 := drift_make_spec('stat3', 'p', params, 3, .stop_on_first_failure, clk)!
			defer {
				spec1.destroy()
				spec3.destroy()
			}
			mut r1 := experiments.run(&bctx_bg, &spec1, drift_welford_cb, unsafe { voidptr(&samples) })!
			mut r3 := experiments.run(&bctx_bg, &spec3, drift_welford_cb, unsafe { voidptr(&samples) })!
			defer {
				r1.destroy()
				r3.destroy()
			}
			m1 := r1.metric_at(0) or { return error('missing m1') }
			n1_sd := if m1.stddev() == none { 'none' } else { 'some' }
			m3 := r3.metric_at(0) or { return error('missing m3') }
			sd3 := m3.stddev() or { return error('missing sd3') }
			n3_kind := if m3.uncertainty_kind == .standard_error_mean {
				'standard_error_mean'
			} else {
				'other'
			}
			items = []f64{cap: 4}
			items << m3.mean
			items << sd3
			items << m3.min_val
			items << m3.max_val
			text_out = 'n1_sd=${n1_sd}|n3_kind=${n3_kind}'
		}
		'run_mixed_replicate_failure' {
			samples := decode_f64_list_exp(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			clk := observe.system_clock_ref(.system_utc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut spec_cont := drift_make_spec('mix', 'p', params, 4, .continue_and_record, clk)!
			mut spec_stop := drift_make_spec('stop', 'p', params, 4, .stop_on_first_failure, clk)!
			defer {
				spec_cont.destroy()
				spec_stop.destroy()
			}
			mut r_cont := experiments.run(&bctx_bg, &spec_cont, drift_mixed_fail_cb, unsafe { voidptr(&samples) })!
			mut r_stop := experiments.run(&bctx_bg, &spec_stop, drift_rep0_fail_cb, unsafe { nil })!
			defer {
				r_cont.destroy()
				r_stop.destroy()
			}
			m := r_cont.metric_at(0) or { return error('missing metric') }
			sd := m.stddev() or { return error('missing stddev') }
			items = []f64{cap: 6}
			items << f64(r_cont.replicates_attempted())
			items << f64(r_cont.replicates_succeeded())
			items << f64(r_cont.replicates_failed())
			items << m.mean
			items << sd
			items << f64(r_cont.artifact_count())
			st_str := if r_cont.status() == .failed { 'failed' } else { 'other' }
			text_out = 'status=${st_str}|stop_att=${r_stop.replicates_attempted()}|stop_fail=${r_stop.replicates_failed()}'
		}
		'artifact_digest_and_ref' {
			txt := ctx.when_str(case_id, 'text_arg')!
			payload := txt.bytes()
			defer {
				unsafe { payload.free() }
			}
			mut art := experiments.new_artifact_from_bytes('art', 'sim', 'text/plain', payload)!
			defer {
				art.destroy()
			}
			mut aref := artifacts.ArtifactRef{}
			art.to_inspect_ref_into(mut aref, '0.1.0', 'mem://art')!
			int_out = i64(aref.byte_len)
			text_out = aref.digest.hex()!
		}
		'sweep_ordering_tuples' {
			clk := observe.system_clock_ref(.system_utc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut base := drift_make_spec('sw', 'p', params, 1, .stop_on_first_failure, clk)!
			defer {
				base.destroy()
			}
			ax_a := [experiments.value_int(1), experiments.value_int(2)]
			ax_b := [experiments.value_int(10), experiments.value_int(20), experiments.value_int(30)]
			axes := [
				experiments.ParameterAxis{
					name:   'a'
					values: ax_a
				},
				experiments.ParameterAxis{
					name:   'b'
					values: ax_b
				},
			]
			defer {
				unsafe {
					ax_a.free()
					ax_b.free()
					axes.free()
				}
			}
			lims := experiments.SweepLimits{
				max_trials:          8
				max_axes:            2
				max_values_per_axis: 4
				max_replicates:      2
			}
			mut sw_lex := experiments.new_parameter_sweep(experiments.SweepConfig{
				axes:           axes
				order:          .lexicographic
				failure_policy: .continue_and_record
				limits:         lims
				nan_policy:     .reject
			})!
			shuf_seed := experiments.new_seed(random.seed_from_u64(1234), .pcg32_v1)!
			mut sw_shuf := experiments.new_parameter_sweep(experiments.SweepConfig{
				axes:           axes
				order:          .shuffled_deterministic
				shuffle_seed:   shuf_seed
				failure_policy: .continue_and_record
				limits:         lims
				nan_policy:     .reject
			})!
			defer {
				sw_lex.destroy()
				sw_shuf.destroy()
			}
			mut sr_lex := experiments.run_sweep(&bctx_bg, &base, &sw_lex, drift_sweep_cb, unsafe { nil })!
			mut sr_shuf := experiments.run_sweep(&bctx_bg, &base, &sw_shuf, drift_sweep_cb, unsafe { nil })!
			defer {
				sr_lex.destroy()
				sr_shuf.destroy()
			}
			items = []f64{cap: 6}
			mut same_metrics := true
			mut diff_order := false
			for pos := 0; pos < 6; pos++ {
				rl := sr_lex.result_at(pos) or { return error('missing lex') }
				rs := sr_shuf.result_at(pos) or { return error('missing shuf') }
				items << f64(rl.trial_index())
				if rl.trial_index() != rs.trial_index() {
					diff_order = true
				}
				tidx := int(rs.trial_index())
				rl_match := sr_lex.result_at(tidx) or { return error('missing lex match') }
				ml := rl_match.find_metric('score') or { return error('missing score') }
				ms := rs.find_metric('score') or { return error('missing score') }
				if ml.mean != ms.mean {
					same_metrics = false
				}
			}
			text_out = 'perm_same_metrics=${same_metrics}|diff_order=${diff_order}'
		}
		'sweep_failure_policies' {
			clk := observe.system_clock_ref(.system_utc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut base := drift_make_spec('swf', 'p', params, 1, .stop_on_first_failure, clk)!
			defer {
				base.destroy()
			}
			ax_a := [experiments.value_int(1), experiments.value_int(2), experiments.value_int(3),
				experiments.value_int(4)]
			axes := [experiments.ParameterAxis{
				name:   'a'
				values: ax_a
			}]
			defer {
				unsafe {
					ax_a.free()
					axes.free()
				}
			}
			lims := experiments.SweepLimits{
				max_trials:          8
				max_axes:            2
				max_values_per_axis: 8
				max_replicates:      2
			}
			mut sw_stop := experiments.new_parameter_sweep(experiments.SweepConfig{
				axes:           axes
				order:          .lexicographic
				failure_policy: .stop_on_first_failure
				limits:         lims
				nan_policy:     .reject
			})!
			mut sw_cont := experiments.new_parameter_sweep(experiments.SweepConfig{
				axes:           axes
				order:          .lexicographic
				failure_policy: .continue_and_record
				limits:         lims
				nan_policy:     .reject
			})!
			defer {
				sw_stop.destroy()
				sw_cont.destroy()
			}
			mut sr_stop := experiments.run_sweep(&bctx_bg, &base, &sw_stop, drift_sweep_fail_trial1_cb, unsafe { nil })!
			mut sr_cont := experiments.run_sweep(&bctx_bg, &base, &sw_cont, drift_sweep_fail_trial1_cb, unsafe { nil })!
			defer {
				sr_stop.destroy()
				sr_cont.destroy()
			}
			items = []f64{cap: 6}
			items << f64(sr_stop.executed_trials())
			items << f64(sr_stop.succeeded_trials())
			items << f64(sr_stop.failed_trials())
			items << f64(sr_cont.executed_trials())
			items << f64(sr_cont.succeeded_trials())
			items << f64(sr_cont.failed_trials())
		}
		'lineage_wall_invariance' {
			t1 := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
			t2 := clock.new_timestamp(1_700_000_500, 123, 0, .utc_z, 3, .manual)!
			mut mc := clock.new_manual_clock(t1, 1000)!
			defer {
				mc.destroy()
			}
			clk := observe.manual_clock_ref(mc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut spec := drift_make_spec('lin', 'p', params, 1, .stop_on_first_failure, clk)!
			defer {
				spec.destroy()
			}
			mut r1 := experiments.run(&bctx_bg, &spec, drift_simple_cb, unsafe { nil })!
			defer {
				r1.destroy()
			}
			mc.set_wall(t2)!
			mc.advance(5_000_000)!
			mut r2 := experiments.run(&bctx_bg, &spec, drift_simple_cb, unsafe { nil })!
			defer {
				r2.destroy()
			}
			repro_eq := r1.repro_digest().equal(r2.repro_digest())
			record_diff := !r1.record_digest().equal(r2.record_digest())
			text_out = 'repro_eq=${repro_eq}|record_diff=${record_diff}'
		}
		'observe_meters_run' {
			mut red := drift_make_redactor()!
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
			mut em := experiments.new_experiment_meters(reg)!
			defer {
				em.destroy()
			}
			clk := observe.system_clock_ref(.system_utc)!
			bctx_bg := bctx.background()
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut spec_ok := drift_make_spec('mok', 'p', params, 1, .stop_on_first_failure, clk)!
			mut spec_fail := drift_make_spec('mfail', 'p', params, 1, .stop_on_first_failure, clk)!
			defer {
				spec_ok.destroy()
				spec_fail.destroy()
			}
			mut r1 := experiments.run_with_meters(&bctx_bg, &spec_ok, drift_simple_cb, unsafe { nil }, mut
				em)!
			mut r2 := experiments.run_with_meters(&bctx_bg, &spec_ok, drift_simple_cb, unsafe { nil }, mut
				em)!
			mut r3 := experiments.run_with_meters(&bctx_bg, &spec_fail, drift_rep0_fail_cb, unsafe { nil }, mut
				em)!
			defer {
				r1.destroy()
				r2.destroy()
				r3.destroy()
			}
			mut snap := reg.snapshot()!
			defer {
				snap.destroy()
			}
			mut trials_total := u64(0)
			mut failures_total := u64(0)
			mut hist_count := u64(0)
			mut succ_count := u64(0)
			for m in snap.metrics {
				if m.name == 'science_experiments_trials_total' {
					for s in m.series {
						trials_total += s.counter_val
						if s.labels.len == 1 && s.labels[0].key == 'status'
							&& s.labels[0].value == 'succeeded' {
							succ_count += s.counter_val
						}
					}
				} else if m.name == 'science_experiments_failures_total' {
					for s in m.series {
						failures_total += s.counter_val
					}
				} else if m.name == 'science_experiments_duration_ms' {
					for s in m.series {
						hist_count += s.hist_count
					}
				}
			}
			t_h := reg.register_counter('exp_shared_trials_total', '1', 'trials')!
			f_h := reg.register_counter('exp_shared_failures_total', '1', 'failures')!
			bounds := [1.0, 10.0, 100.0]
			defer {
				unsafe { bounds.free() }
			}
			d_h := reg.register_histogram('exp_shared_duration_ms', 'ms', 'dur', bounds)!
			mut em2 := experiments.new_experiment_meters_from_handles(reg, t_h, f_h, d_h)!
			defer {
				em2.destroy()
			}
			items = []f64{cap: 4}
			items << f64(trials_total)
			items << f64(failures_total)
			items << f64(hist_count)
			items << f64(succ_count)
			text_out = 'shared_handles_ok=${em2.is_valid()}'
		}
		'sweep_canceled_and_deadline' {
			t1 := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
			mut mc := clock.new_manual_clock(t1, 1000)!
			defer {
				mc.destroy()
			}
			mono := mc.monotonic_source()!
			clk := observe.manual_clock_ref(mc)!
			params := []experiments.Param{}
			defer {
				unsafe { params.free() }
			}
			mut spec := drift_make_spec('ctx', 'p', params, 2, .stop_on_first_failure, clk)!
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
			mut r_c := experiments.run(&c_ctx, &spec, drift_simple_cb, unsafe { nil })!
			defer {
				r_c.destroy()
			}
			mut d_ctx, mut d_cancel := bctx.with_deadline_bounded(mut root_c, 1500, 4, 4)!
			defer {
				d_cancel.close()
				d_ctx.destroy()
			}
			mc.advance(1000)!
			mut r_d := experiments.run(&d_ctx, &spec, drift_simple_cb, unsafe { nil })!
			defer {
				r_d.destroy()
			}
			cs := if r_c.status() == .canceled { 'canceled' } else { 'other' }
			ds := if r_d.status() == .deadline_exceeded { 'deadline_exceeded' } else { 'other' }
			text_out = 'cancel=${cs}|deadline=${ds}'
		}
		'experiments_zero_and_unset' {
			mut spec_code := ''
			if _ := (experiments.ExperimentConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				spec_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut seed_code := ''
			if _ := experiments.new_seed(random.seed_from_u64(1), .unset) {
			} else {
				seed_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut sweep_zero := ''
			if _ := (experiments.SweepConfig{}).validate() {
			} else {
				sweep_zero = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			ax_vals := [experiments.value_int(1)]
			axes := [experiments.ParameterAxis{
				name:   'a'
				values: ax_vals
			}]
			defer {
				unsafe {
					ax_vals.free()
					axes.free()
				}
			}
			lims := experiments.SweepLimits{
				max_trials:          4
				max_axes:            2
				max_values_per_axis: 4
				max_replicates:      2
			}
			mut sweep_unset := ''
			if _ := (experiments.SweepConfig{
				axes:       axes
				limits:     lims
				nan_policy: .reject
			}).validate() {
			} else {
				sweep_unset = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut lex_seed := ''
			if _ := (experiments.SweepConfig{
				axes:           axes
				order:          .lexicographic
				shuffle_seed:   experiments.new_seed(random.seed_from_u64(1), .pcg32_v1)!
				failure_policy: .stop_on_first_failure
				limits:         lims
				nan_policy:     .reject
			}).validate() {
			} else {
				lex_seed = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut lim_code := ''
			lims_small := experiments.SweepLimits{
				max_trials:          1
				max_axes:            1
				max_values_per_axis: 1
				max_replicates:      1
			}
			ax2 := [experiments.value_int(1), experiments.value_int(2)]
			axes2 := [experiments.ParameterAxis{
				name:   'a'
				values: ax2
			}]
			defer {
				unsafe {
					ax2.free()
					axes2.free()
				}
			}
			if _ := (experiments.SweepConfig{
				axes:           axes2
				order:          .lexicographic
				failure_policy: .stop_on_first_failure
				limits:         lims_small
				nan_policy:     .reject
			}).validate() {
			} else {
				lim_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nan_code := ''
			clk := observe.system_clock_ref(.system_utc)!
			bad_p := [experiments.param_float('x', math.nan())]
			defer {
				unsafe { bad_p.free() }
			}
			if mut _ := drift_make_spec('nan', 'p', bad_p, 1, .stop_on_first_failure, clk) {
			} else {
				nan_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			bctx_bg := bctx.background()
			zspec := experiments.ExperimentSpec{}
			if mut _ := experiments.run(&bctx_bg, &zspec, drift_simple_cb, unsafe { nil }) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'spec=${spec_code}|seed=${seed_code}|sweep_zero=${sweep_zero}|sweep_unset=${sweep_unset}|lex_seed=${lex_seed}|lim=${lim_code}|nan_param=${nan_code}|uninit=${uninit_code}'
			unsafe {
				spec_code.free()
				seed_code.free()
				sweep_zero.free()
				sweep_unset.free()
				lex_seed.free()
				lim_code.free()
				nan_code.free()
				uninit_code.free()
			}
		}
		else {
			return error('unsupported science-experiments operation: ${op}')
		}
	}

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_json)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
			if items_json.cap > 0 {
				items_json.free()
			}
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation(case_id, payload)
	}
}

fn test_science_experiments_contract() ! {
	cases := [
		'spec-digest-golden-canonical-and-boundary-distinct',
		'seed-prng-versioned-and-golden-derive',
		'run-replicates-welford-and-single-sample-none',
		'run-mixed-success-replicates-discard-failed-output',
		'artifact-golden-sha256-and-inspect-ref',
		'sweep-lexicographic-and-shuffled-tuple-order',
		'sweep-stop-vs-continue-failure-policies',
		'lineage-repro-digest-wall-clock-invariant',
		'observe-meters-counts-and-shared-handles',
		'cooperative-context-cancellation-and-deadline',
		'unset-policy-limits-nonfinite-param-and-zero-value-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'science-experiments'
		test:     'tools.drift.tests.science_experiments_drift_test#test_science_experiments_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_experiments_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
