module main

import base.clock
import base.context as bctx
import base.errors
import inspect
import kernels.random
import observe
import observe.meters
import science.experiments

fn sweep_trial(ctx &bctx.Context, input &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {
	_ = ctx
	_ = user_data
	mut rng := input.seed.new_rng()!
	scale_param := input.find_param('scale') or { return error('missing scale') }
	noise := rng.next_f64_unit()!
	out.record_metric('score', scale_param.value.float_val + 0.01 * noise)!
	tag := [u8(0x53), 0x43, 0x49]
	defer {
		unsafe { tag.free() }
	}
	out.record_artifact_bytes('summary.bin', 'sweep_trial', 'application/octet-stream',
		tag)!
}

fn run() ! {
	wall := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(wall, 1000)!
	defer {
		mc.destroy()
	}
	clk := observe.manual_clock_ref(mc)!

	keys := ['secret']
	defer {
		unsafe { (&array(&keys)).free() }
	}
	mut red := observe.new_redactor(observe.RedactionConfig{
		policy:          errors.RedactionPolicy{
			sensitive_keys: keys
			replacement:    '[REDACTED]'
		}
		max_key_bytes:   64
		max_value_bytes: 128
		max_input_bytes: 512
		value_overflow:  .truncate
	})!
	defer {
		red.destroy()
	}
	mut reg := meters.new_registry(meters.RegistryConfig{
		max_metrics:           8
		max_series_per_metric: 8
		max_total_series:      16
		max_labels_per_series: 4
		max_label_key_bytes:   32
		max_label_value_bytes: 64
		max_histogram_buckets: 16
		overflow_policy:       .reject
		redactor:              red.ref()!
	})!
	defer {
		reg.destroy()
	}
	mut em := experiments.new_experiment_meters(reg)!
	defer {
		em.destroy()
	}

	input_bytes := [u8(10), 20, 30]
	defer {
		unsafe { input_bytes.free() }
	}
	base_params := [experiments.param_float('scale', 1.0)]
	defer {
		unsafe { base_params.free() }
	}
	mut spec := experiments.new_experiment_spec(experiments.ExperimentConfig{
		name:                     'scaling-study'
		protocol:                 'grid-v1'
		version:                  '0.1.0'
		env_label:                'ci-cpu'
		toolchain:                inspect.ToolchainPin{
			v_version:   '0.5.3'
			v_commit:    'c53fad065b549fcb50406f59aeea1b1c320541af'
			c_compiler:  'gcc'
			target_os:   'linux'
			target_arch: 'x86_64'
		}
		input_digest:             inspect.sha256_bytes(input_bytes)
		seed:                     experiments.new_seed(random.seed_from_u64(7), .xoshiro256ss_v1)!
		replicates:               2
		replicate_failure_policy: .stop_on_first_failure
		max_metrics:              4
		max_artifacts:            4
		nan_policy:               .reject
		clock:                    clk
		params:                   base_params
	})!
	defer {
		spec.destroy()
	}

	axis_vals := [experiments.value_float(1.0), experiments.value_float(2.0)]
	defer {
		unsafe { axis_vals.free() }
	}
	axes := [
		experiments.ParameterAxis{
			name:   'scale'
			values: axis_vals
		},
	]
	defer {
		unsafe { axes.free() }
	}
	mut sweep := experiments.new_parameter_sweep(experiments.SweepConfig{
		axes:           axes
		order:          .lexicographic
		failure_policy: .continue_and_record
		limits:         experiments.SweepLimits{
			max_trials:          16
			max_axes:            4
			max_values_per_axis: 8
			max_replicates:      8
		}
		nan_policy:     .reject
	})!
	defer {
		sweep.destroy()
	}

	ctx := bctx.background()
	mut rep := experiments.run_sweep_with_meters(&ctx, &spec, &sweep, sweep_trial, unsafe { nil }, mut
		em)!
	defer {
		rep.destroy()
	}
	assert rep.status() == .succeeded
	assert rep.succeeded_trials() == 2
	println('experiments example: executed=${rep.executed_trials()} succeeded=${rep.succeeded_trials()}')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('experiments example failed')
		exit(1)
	}
}
