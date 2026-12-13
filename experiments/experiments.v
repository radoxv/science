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

const max_u32_bound = u64(0xffffffff)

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
	if v.kind == .str_val && u64(v.str_val.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'string parameter length exceeds u32 canonical limit')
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
	if u64(p.name.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'parameter name length exceeds u32 canonical limit')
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
	if u64(c.replicates) > max_u32_bound || u64(c.max_metrics) > max_u32_bound
		|| u64(c.max_artifacts) > max_u32_bound || u64(c.params.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'experiment spec count or length exceeds u32 canonical limit')
	}
	if c.name == '' || c.protocol == '' || c.version == '' || c.env_label == '' {
		return errors.new_literal(err_invalid_spec, .invalid_input, 'experiment name, protocol, version, and env_label are required')
	}
	if u64(c.name.len) > max_u32_bound || u64(c.protocol.len) > max_u32_bound
		|| u64(c.version.len) > max_u32_bound || u64(c.env_label.len) > max_u32_bound
		|| u64(c.toolchain.v_version.len) > max_u32_bound
		|| u64(c.toolchain.v_commit.len) > max_u32_bound
		|| u64(c.toolchain.c_compiler.len) > max_u32_bound
		|| u64(c.toolchain.target_os.len) > max_u32_bound
		|| u64(c.toolchain.target_arch.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'experiment spec count or length exceeds u32 canonical limit')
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
	mut out := ExperimentSpec{}
	out.exp_name = cfg.name.clone()
	out.exp_protocol = cfg.protocol.clone()
	out.exp_version = cfg.version.clone()
	out.env_lbl = cfg.env_label.clone()
	out.pin = inspect.ToolchainPin{
		v_version:   cfg.toolchain.v_version.clone()
		v_commit:    cfg.toolchain.v_commit.clone()
		c_compiler:  cfg.toolchain.c_compiler.clone()
		target_os:   cfg.toolchain.target_os.clone()
		target_arch: cfg.toolchain.target_arch.clone()
	}
	out.in_digest = cfg.input_digest
	out.base_seed = cfg.seed
	out.n_replicates = cfg.replicates
	out.rep_fail_pol = cfg.replicate_failure_policy
	out.lim_metrics = cfg.max_metrics
	out.lim_artifacts = cfg.max_artifacts
	out.nan_pol = cfg.nan_policy
	out.clk = cfg.clock
	out.sorted_params = []Param{cap: cfg.params.len}
	for p in cfg.params {
		out.sorted_params << clone_param(p)
	}
	sort_params_by_name(mut out.sorted_params)
	out.digest = compute_spec_digest(out)
	out.initialized = true
	return out
}

fn clone_str(s string) string {
	return if s != '' { s.clone() } else { '' }
}

fn clone_param_value(v ParamValue) ParamValue {
	return ParamValue{
		kind:      v.kind
		int_val:   v.int_val
		float_val: v.float_val
		bool_val:  v.bool_val
		str_val:   if v.kind == .str_val { clone_str(v.str_val) } else { '' }
	}
}

fn clone_param(p Param) Param {
	return Param{
		name:  clone_str(p.name)
		value: clone_param_value(p.value)
	}
}

fn sort_params_by_name(mut params []Param) {
	for i := 1; i < params.len; i++ {
		key := params[i]
		mut j := i - 1
		for j >= 0 && params[j].name > key.name {
			params[j + 1] = params[j]
			j--
		}
		params[j + 1] = key
	}
}

@[inline]
fn canonical_f64_bits(v f64) u64 {
	if math.is_nan(v) {
		return u64(0x7ff8000000000000)
	}
	if v == 0.0 {
		return u64(0)
	}
	return math.f64_bits(v)
}

@[inline]
fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & u32(0xff))
	buf << u8((v >> 8) & u32(0xff))
	buf << u8((v >> 16) & u32(0xff))
	buf << u8((v >> 24) & u32(0xff))
}

@[inline]
fn append_u64_le(mut buf []u8, v u64) {
	buf << u8(v & u64(0xff))
	buf << u8((v >> 8) & u64(0xff))
	buf << u8((v >> 16) & u64(0xff))
	buf << u8((v >> 24) & u64(0xff))
	buf << u8((v >> 32) & u64(0xff))
	buf << u8((v >> 40) & u64(0xff))
	buf << u8((v >> 48) & u64(0xff))
	buf << u8((v >> 56) & u64(0xff))
}

@[inline]
fn append_i64_le(mut buf []u8, v i64) {
	append_u64_le(mut buf, u64(v))
}

@[inline]
fn append_f64_le(mut buf []u8, v f64) {
	append_u64_le(mut buf, canonical_f64_bits(v))
}

fn append_raw_str(mut buf []u8, s string) {
	for i := 0; i < s.len; i++ {
		buf << s[i]
	}
}

fn append_lp_str(mut buf []u8, s string) {
	append_u32_le(mut buf, u32(s.len))
	append_raw_str(mut buf, s)
}

fn append_digest_raw(mut buf []u8, d inspect.Digest) {
	raw := d.bytes()
	for i := 0; i < 32; i++ {
		buf << raw[i]
	}
}

fn compute_spec_digest(s ExperimentSpec) inspect.Digest {
	domain := 'science.experiments.spec.v1'
	seed_tag := s.base_seed.version_tag()
	mut total_len := domain.len + 1 + 4 + s.exp_name.len + 4 + s.exp_protocol.len + 4 +
		s.exp_version.len + 4 + s.env_lbl.len + 4 + s.pin.v_version.len + 4 +
		s.pin.v_commit.len + 4 + s.pin.c_compiler.len + 4 + s.pin.target_os.len + 4 +
		s.pin.target_arch.len + 32 + 4 + seed_tag.len + 8 + 8 + 4 + 4 + 4 + 1 + 1 + 4
	for p in s.sorted_params {
		total_len += 4 + p.name.len + 1
		match p.value.kind {
			.int_val, .float_val { total_len += 8 }
			.bool_val { total_len += 1 }
			.str_val { total_len += 4 + p.value.str_val.len }
			.unset {}
		}
	}
	mut buf := []u8{cap: total_len}
	defer {
		unsafe { buf.free() }
	}
	append_raw_str(mut buf, domain)
	buf << u8(0)
	append_lp_str(mut buf, s.exp_name)
	append_lp_str(mut buf, s.exp_protocol)
	append_lp_str(mut buf, s.exp_version)
	append_lp_str(mut buf, s.env_lbl)
	append_lp_str(mut buf, s.pin.v_version)
	append_lp_str(mut buf, s.pin.v_commit)
	append_lp_str(mut buf, s.pin.c_compiler)
	append_lp_str(mut buf, s.pin.target_os)
	append_lp_str(mut buf, s.pin.target_arch)
	append_digest_raw(mut buf, s.in_digest)
	append_lp_str(mut buf, seed_tag)
	raw_seed := s.base_seed.raw_seed()
	append_u64_le(mut buf, raw_seed.lo)
	append_u64_le(mut buf, raw_seed.hi)
	append_u32_le(mut buf, u32(s.n_replicates))
	append_u32_le(mut buf, u32(s.lim_metrics))
	append_u32_le(mut buf, u32(s.lim_artifacts))
	buf << u8(s.nan_pol)
	buf << u8(s.rep_fail_pol)
	append_u32_le(mut buf, u32(s.sorted_params.len))
	for p in s.sorted_params {
		append_lp_str(mut buf, p.name)
		buf << u8(p.value.kind)
		match p.value.kind {
			.int_val { append_i64_le(mut buf, p.value.int_val) }
			.float_val { append_f64_le(mut buf, p.value.float_val) }
			.bool_val { buf << if p.value.bool_val { u8(1) } else { u8(0) } }
			.str_val { append_lp_str(mut buf, p.value.str_val) }
			.unset {}
		}
	}
	return inspect.sha256_bytes(buf)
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
