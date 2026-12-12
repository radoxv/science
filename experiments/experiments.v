// Module experiments provides reproducible scientific experiment specs
// (`ExperimentSpec`), versioned deterministic PRNG seeds (`Seed`), content-addressed
// artifacts (`Artifact` over `inspect.Digest`), bounded parameter sweeps
// (`ParameterSweep`), replicate statistical results (`Result`), and optional
// bounded-cardinality `observe.meters` telemetry.
module experiments

import base.errors
import inspect
import kernels
import math
import observe

// Stable local error codes for module science.experiments (232500..232999).
pub const err_invalid_policy = 232501
pub const err_uninitialized = 232502
pub const err_invalid_spec = 232503
pub const err_invalid_seed = 232504
pub const err_invalid_param = 232505
pub const err_duplicate_param = 232506
pub const err_invalid_artifact = 232507
pub const err_invalid_sweep = 232508
pub const err_limit_exceeded = 232509
pub const err_overflow = 232510
pub const err_nan_or_inf = 232511
pub const err_nil_callback = 232512
pub const err_out_of_bounds = 232513
pub const err_allocation_failed = 232514

const err_stub_not_impl = 230499

// ReplicateFailurePolicy controls how replicate execution reacts when one replicate
// of a multi-replicate run fails. Zero value `.unset` fails closed.
pub enum ReplicateFailurePolicy {
	unset
	stop_on_first_failure
	continue_and_record
}

// ParamKind selects the typed scalar payload of an experiment parameter.
// Zero value `.unset` fails closed.
pub enum ParamKind {
	unset
	int_val
	float_val
	bool_val
	str_val
}

// ParamValue holds a typed scalar value for an experiment parameter or sweep axis.
// Zero value fails closed.
pub struct ParamValue {
pub:
	kind      ParamKind
	int_val   i64
	float_val f64
	bool_val  bool
	str_val   string
}

// validate verifies that v has an explicit ParamKind and finite float under nan_policy.
pub fn (v ParamValue) validate(nan_policy kernels.NanPolicy) ! {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if v.kind == .unset {
		return errors.new_literal(err_invalid_param, .invalid_input, 'unset parameter value kind')
	}
	if v.kind == .float_val && nan_policy == .reject && !math.is_finite(v.float_val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite float parameter under reject policy')
	}
}

// value_int constructs an integer ParamValue.
pub fn value_int(v i64) ParamValue {
	return ParamValue{
		kind:    .int_val
		int_val: v
	}
}

// value_float constructs a floating-point ParamValue.
pub fn value_float(v f64) ParamValue {
	return ParamValue{
		kind:      .float_val
		float_val: v
	}
}

// value_bool constructs a boolean ParamValue.
pub fn value_bool(v bool) ParamValue {
	return ParamValue{
		kind:     .bool_val
		bool_val: v
	}
}

// value_str constructs a string ParamValue (borrowed view; owned types clone on copy).
pub fn value_str(v string) ParamValue {
	return ParamValue{
		kind:    .str_val
		str_val: v
	}
}

// Param binds a non-empty parameter name to a typed ParamValue.
pub struct Param {
pub:
	name  string
	value ParamValue
}

// validate verifies that name is non-empty and value is valid under nan_policy.
pub fn (p Param) validate(nan_policy kernels.NanPolicy) ! {
	if p.name == '' {
		return errors.new_literal(err_invalid_param, .invalid_input, 'parameter name cannot be empty')
	}
	p.value.validate(nan_policy)!
}

// param_int constructs a named integer Param.
pub fn param_int(name string, v i64) Param {
	return Param{
		name:  name
		value: value_int(v)
	}
}

// param_float constructs a named floating-point Param.
pub fn param_float(name string, v f64) Param {
	return Param{
		name:  name
		value: value_float(v)
	}
}

// param_bool constructs a named boolean Param.
pub fn param_bool(name string, v bool) Param {
	return Param{
		name:  name
		value: value_bool(v)
	}
}

// param_str constructs a named string Param.
pub fn param_str(name string, v string) Param {
	return Param{
		name:  name
		value: value_str(v)
	}
}

// ExperimentConfig specifies all mandatory provenance, PRNG, resource, and clock
// inputs for constructing an immutable `ExperimentSpec`. Zero value fails closed.
pub struct ExperimentConfig {
pub:
	name                     string
	protocol                 string
	version                  string
	env_label                string
	toolchain                inspect.ToolchainPin
	input_digest             inspect.Digest
	seed                     Seed
	replicates               int
	replicate_failure_policy ReplicateFailurePolicy
	max_metrics              int
	max_artifacts            int
	nan_policy               kernels.NanPolicy
	clock                    observe.ClockRef
	params                   []Param
}

// validate verifies all mandatory spec metadata, toolchain pin, digest, seed,
// limits, clock, and parameter uniqueness/validity.
pub fn (c ExperimentConfig) validate() ! {
	if c.nan_policy == .unset || c.replicate_failure_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy or replicate_failure_policy in ExperimentConfig')
	}
	if !c.clock.is_valid() {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid clock in ExperimentConfig')
	}
	if c.replicates <= 0 || c.max_metrics <= 0 || c.max_artifacts <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'replicates, max_metrics, and max_artifacts must be positive')
	}
	if c.name == '' || c.protocol == '' || c.version == '' || c.env_label == '' {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'experiment name, protocol, version, and env_label are required')
	}
	c.toolchain.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_spec, .invalid_input, 'invalid toolchain pin in ExperimentConfig')
	}
	if !c.input_digest.is_valid() {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'invalid input_digest in ExperimentConfig')
	}
	if !c.seed.is_valid() {
		return errors.new_literal(err_invalid_seed, .invalid_input, 'uninitialized seed in ExperimentConfig')
	}
	for i := 0; i < c.params.len; i++ {
		c.params[i].validate(c.nan_policy)!
		for j := i + 1; j < c.params.len; j++ {
			if c.params[i].name == c.params[j].name {
				return errors.new_literal(err_duplicate_param, .conflict, 'duplicate parameter name in ExperimentConfig')
			}
		}
	}
}

// ExperimentSpec owns a validated, canonically ordered experiment specification
// and its deterministic SHA-256 `spec_digest`.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct ExperimentSpec {
mut:
	exp_name      string
	exp_protocol  string
	exp_version   string
	env_lbl       string
	pin           inspect.ToolchainPin
	in_digest     inspect.Digest
	base_seed     Seed
	n_replicates  int
	rep_fail_pol  ReplicateFailurePolicy
	lim_metrics   int
	lim_artifacts int
	nan_pol       kernels.NanPolicy
	clk           observe.ClockRef
	sorted_params []Param
	digest        inspect.Digest
	initialized   bool
}

// new_experiment_spec deep-clones and canonically hashes cfg into an owned ExperimentSpec.
pub fn new_experiment_spec(cfg ExperimentConfig) !ExperimentSpec {
	cfg.validate()!
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether s holds a live initialized ExperimentSpec.
pub fn (s &ExperimentSpec) is_valid() bool {
	return s.initialized && s.digest.is_valid()
}

// name returns the experiment name (empty if uninitialized).
pub fn (s &ExperimentSpec) name() string {
	return if s.is_valid() { s.exp_name } else { '' }
}

// protocol returns the experiment protocol identifier (empty if uninitialized).
pub fn (s &ExperimentSpec) protocol() string {
	return if s.is_valid() { s.exp_protocol } else { '' }
}

// version returns the experiment version string (empty if uninitialized).
pub fn (s &ExperimentSpec) version() string {
	return if s.is_valid() { s.exp_version } else { '' }
}

// env_label returns the recorded environment label (empty if uninitialized).
pub fn (s &ExperimentSpec) env_label() string {
	return if s.is_valid() { s.env_lbl } else { '' }
}

// toolchain returns a borrowed view of the pinned `inspect.ToolchainPin`.
pub fn (s &ExperimentSpec) toolchain() inspect.ToolchainPin {
	return if s.is_valid() { s.pin } else { inspect.ToolchainPin{} }
}

// input_digest returns the content digest of the experiment input dataset.
pub fn (s &ExperimentSpec) input_digest() inspect.Digest {
	return if s.is_valid() { s.in_digest } else { inspect.Digest{} }
}

// spec_digest returns the canonical parameter-order-invariant SHA-256 digest of s.
pub fn (s &ExperimentSpec) spec_digest() inspect.Digest {
	return if s.is_valid() { s.digest } else { inspect.Digest{} }
}

// seed returns the base deterministic Seed of s.
pub fn (s &ExperimentSpec) seed() Seed {
	return if s.is_valid() { s.base_seed } else { Seed{} }
}

// replicates returns the configured replicate count (0 if uninitialized).
pub fn (s &ExperimentSpec) replicates() int {
	return if s.is_valid() { s.n_replicates } else { 0 }
}

// replicate_failure_policy returns the explicit ReplicateFailurePolicy of s.
pub fn (s &ExperimentSpec) replicate_failure_policy() ReplicateFailurePolicy {
	return if s.is_valid() { s.rep_fail_pol } else { .unset }
}

// param_count returns the number of parameters in s (0 if uninitialized).
pub fn (s &ExperimentSpec) param_count() int {
	return if s.is_valid() { s.sorted_params.len } else { 0 }
}

// param_at returns a borrowed view of the i-th canonically sorted Param, or none when
// uninitialized or out of bounds (non-Result return avoids V 0.5.3 -gc none memdup escape).
pub fn (s &ExperimentSpec) param_at(index int) ?Param {
	if !s.is_valid() || index < 0 || index >= s.sorted_params.len {
		return none
	}
	return s.sorted_params[index]
}

// find_param returns a borrowed view of the parameter named `name`, or none if absent.
pub fn (s &ExperimentSpec) find_param(name string) ?Param {
	if !s.is_valid() {
		return none
	}
	for p in s.sorted_params {
		if p.name == name {
			return p
		}
	}
	return none
}

// destroy releases all owned strings and parameter slices idempotently (safe on partial init).
pub fn (mut s ExperimentSpec) destroy() {
	unsafe {
		if s.exp_name.len > 0 {
			s.exp_name.free()
		}
		if s.exp_protocol.len > 0 {
			s.exp_protocol.free()
		}
		if s.exp_version.len > 0 {
			s.exp_version.free()
		}
		if s.env_lbl.len > 0 {
			s.env_lbl.free()
		}
		if s.pin.v_version.len > 0 {
			s.pin.v_version.free()
		}
		if s.pin.v_commit.len > 0 {
			s.pin.v_commit.free()
		}
		if s.pin.c_compiler.len > 0 {
			s.pin.c_compiler.free()
		}
		if s.pin.target_os.len > 0 {
			s.pin.target_os.free()
		}
		if s.pin.target_arch.len > 0 {
			s.pin.target_arch.free()
		}
		for i := 0; i < s.sorted_params.len; i++ {
			if s.sorted_params[i].name.len > 0 {
				s.sorted_params[i].name.free()
			}
			if s.sorted_params[i].value.kind == .str_val && s.sorted_params[i].value.str_val.len > 0 {
				s.sorted_params[i].value.str_val.free()
			}
		}
		if s.sorted_params.cap > 0 {
			s.sorted_params.free()
		}
	}
	s = ExperimentSpec{}
}
