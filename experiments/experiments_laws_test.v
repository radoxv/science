module experiments

import base.context as bctx
import inspect
import kernels.random
import math
import observe

fn law_make_pin() inspect.ToolchainPin {
	return inspect.ToolchainPin{
		v_version:   '0.5.3'
		v_commit:    'c53fad065b549fcb50406f59aeea1b1c320541af'
		c_compiler:  'gcc'
		target_os:   'linux'
		target_arch: 'x86_64'
	}
}

fn law_trial_rng_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	mut rng := input.seed.new_rng()!
	v := f64(rng.next_u64()! & u64(0xffff)) / 65536.0
	p_off := input.find_param('offset') or { param_float('offset', 0.0) }
	out.record_metric('y', v + p_off.value.float_val)!
}

fn law_oracle_cb(ctx &bctx.Context, input &TrialInput, mut out TrialOutput, user_data voidptr) ! {
	_ = ctx
	samples := unsafe { &[]f64(user_data) }
	out.record_metric('val', (*samples)[input.replicate_index])!
}

fn test_experiments_error_code_range() {
	assert err_invalid_policy >= 232500 && err_allocation_failed <= 232999
}

fn test_law_deterministic_reproducibility_and_param_order_invariance() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	s_seed := new_seed(random.seed_from_u64(314159), .pcg32_v1)!
	in_bytes := 'law-input'.bytes()
	defer {
		unsafe { in_bytes.free() }
	}
	in_dig := inspect.sha256_bytes(in_bytes)

	p_a := [
		param_int('n', 10),
		param_float('offset', 1.25),
		param_bool('flag', true),
		param_str('tag', 'alpha'),
	]
	p_b := [
		param_str('tag', 'alpha'),
		param_bool('flag', true),
		param_float('offset', 1.25),
		param_int('n', 10),
	]
	defer {
		unsafe {
			p_a.free()
			p_b.free()
		}
	}

	mut spec_a := new_experiment_spec(ExperimentConfig{
		name:                     'law_repro'
		protocol:                 'p'
		version:                  '0.1.0'
		env_label:                'test'
		toolchain:                law_make_pin()
		input_digest:             in_dig
		seed:                     s_seed
		replicates:               4
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            2
		nan_policy:               .reject
		clock:                    clk
		params:                   p_a
	})!
	mut spec_b := new_experiment_spec(ExperimentConfig{
		name:                     'law_repro'
		protocol:                 'p'
		version:                  '0.1.0'
		env_label:                'test'
		toolchain:                law_make_pin()
		input_digest:             in_dig
		seed:                     s_seed
		replicates:               4
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            2
		nan_policy:               .reject
		clock:                    clk
		params:                   p_b
	})!
	defer {
		spec_a.destroy()
		spec_b.destroy()
	}

	assert spec_a.spec_digest().equal(spec_b.spec_digest())

	mut r1 := run(&ctx, &spec_a, law_trial_rng_cb, unsafe { nil })!
	mut r2 := run(&ctx, &spec_b, law_trial_rng_cb, unsafe { nil })!
	defer {
		r1.destroy()
		r2.destroy()
	}
	assert r1.repro_digest().equal(r2.repro_digest())
	m1 := r1.find_metric('y') or {
		assert false
		MetricSummary{}
	}
	m2 := r2.find_metric('y') or {
		assert false
		MetricSummary{}
	}
	assert m1.mean == m2.mean
}

fn test_law_derived_prng_stream_distinctness() ! {
	base := new_seed(random.seed_from_u64(2026), .pcg32_v1)!
	mut seen_lo := []u64{cap: 16}
	mut seen_hi := []u64{cap: 16}
	defer {
		unsafe {
			seen_lo.free()
			seen_hi.free()
		}
	}
	for t := u64(0); t < 4; t++ {
		for r := u64(0); r < 4; r++ {
			d := base.derive(t, r)!
			raw := d.raw_seed()
			for i := 0; i < seen_lo.len; i++ {
				assert !(seen_lo[i] == raw.lo && seen_hi[i] == raw.hi)
			}
			seen_lo << raw.lo
			seen_hi << raw.hi
		}
	}
}

fn test_law_sweep_completeness_and_permutation_invariance() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	s_seed := new_seed(random.seed_from_u64(77), .pcg32_v1)!
	in_bytes := 'sweep-law'.bytes()
	base_params := []Param{}
	defer {
		unsafe {
			in_bytes.free()
			base_params.free()
		}
	}
	mut base := new_experiment_spec(ExperimentConfig{
		name:                     'law_sweep'
		protocol:                 'p'
		version:                  '0.1.0'
		env_label:                'test'
		toolchain:                law_make_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s_seed
		replicates:               2
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            2
		nan_policy:               .reject
		clock:                    clk
		params:                   base_params
	})!
	defer {
		base.destroy()
	}

	ax_vals := [value_float(0.5), value_float(1.5), value_float(2.5), value_float(3.5)]
	axes := [ParameterAxis{
		name:   'offset'
		values: ax_vals
	}]
	defer {
		unsafe {
			ax_vals.free()
			axes.free()
		}
	}
	lims := SweepLimits{
		max_trials:          8
		max_axes:            2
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
	shuf_seed := new_seed(random.seed_from_u64(999), .xoshiro256ss_v1)!
	mut sw_shuf := new_parameter_sweep(SweepConfig{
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

	mut sr_lex := run_sweep(&ctx, &base, &sw_lex, law_trial_rng_cb, unsafe { nil })!
	mut sr_shuf := run_sweep(&ctx, &base, &sw_shuf, law_trial_rng_cb, unsafe { nil })!
	defer {
		sr_lex.destroy()
		sr_shuf.destroy()
	}

	mut visited := [false, false, false, false]!
	for pos := 0; pos < 4; pos++ {
		rs := sr_shuf.result_at(pos) or {
			assert false
			&RunReport(unsafe { nil })
		}
		tidx := int(rs.trial_index())
		assert tidx >= 0 && tidx < 4
		assert !visited[tidx]
		visited[tidx] = true
		rl := sr_lex.result_at(tidx) or {
			assert false
			&RunReport(unsafe { nil })
		}
		ms := rs.find_metric('y') or {
			assert false
			MetricSummary{}
		}
		ml := rl.find_metric('y') or {
			assert false
			MetricSummary{}
		}
		assert ms.mean == ml.mean
	}
}

fn test_law_statistical_honesty_independent_oracle() ! {
	clk := observe.system_clock_ref(.system_utc)!
	ctx := bctx.background()
	s_seed := new_seed(random.seed_from_u64(101), .pcg32_v1)!
	in_bytes := 'stats-law'.bytes()
	base_params := []Param{}
	defer {
		unsafe {
			in_bytes.free()
			base_params.free()
		}
	}

	mut rng := s_seed.new_rng()!
	n := 12
	mut samples := []f64{cap: n}
	defer {
		unsafe { samples.free() }
	}
	for i := 0; i < n; i++ {
		_ = i
		samples << f64(rng.next_u64()! & u64(0xfff)) / 100.0
	}

	// Independent two-pass oracle
	mut sum := 0.0
	for v in samples {
		sum += v
	}
	oracle_mean := sum / f64(n)
	mut ss := 0.0
	for v in samples {
		d := v - oracle_mean
		ss += d * d
	}
	oracle_sd := math.sqrt(ss / f64(n - 1))
	oracle_sem := oracle_sd / math.sqrt(f64(n))

	mut spec := new_experiment_spec(ExperimentConfig{
		name:                     'law_stats'
		protocol:                 'p'
		version:                  '0.1.0'
		env_label:                'test'
		toolchain:                law_make_pin()
		input_digest:             inspect.sha256_bytes(in_bytes)
		seed:                     s_seed
		replicates:               n
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              2
		max_artifacts:            1
		nan_policy:               .reject
		clock:                    clk
		params:                   base_params
	})!
	defer {
		spec.destroy()
	}

	mut rep := run(&ctx, &spec, law_oracle_cb, unsafe { voidptr(&samples) })!
	defer {
		rep.destroy()
	}
	m := rep.find_metric('val') or {
		assert false
		MetricSummary{}
	}
	assert math.abs(m.mean - oracle_mean) < 1e-11
	sd := m.stddev() or {
		assert false
		0.0
	}
	sem := m.sem() or {
		assert false
		0.0
	}
	assert math.abs(sd - oracle_sd) < 1e-11
	assert math.abs(sem - oracle_sem) < 1e-11
}
