module experiments

import base.errors
import kernels

// SweepOrder selects deterministic trial execution order over a parameter grid.
// Zero value `.unset` fails closed.
pub enum SweepOrder {
	unset
	lexicographic
	shuffled_deterministic
}

// SweepFailurePolicy selects whether a parameter sweep halts on the first failed
// trial or continues executing remaining trials while recording every failure.
// Zero value `.unset` fails closed.
pub enum SweepFailurePolicy {
	unset
	stop_on_first_failure
	continue_and_record
}

// SweepLimits bounds parameter sweep cardinality and resource usage.
// Zero value fails closed.
pub struct SweepLimits {
pub:
	max_trials          int
	max_axes            int
	max_values_per_axis int
	max_replicates      int
}

// validate verifies that all four limits in l are strictly positive.
pub fn (l SweepLimits) validate() ! {
	if l.max_trials <= 0 || l.max_axes <= 0 || l.max_values_per_axis <= 0 || l.max_replicates <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'sweep limits must be positive')
	}
	if u64(l.max_trials) > max_u32_bound || u64(l.max_axes) > max_u32_bound
		|| u64(l.max_values_per_axis) > max_u32_bound || u64(l.max_replicates) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'sweep limit exceeds u32 canonical limit')
	}
}

// ParameterAxis defines one named parameter dimension and its ordered candidate values.
pub struct ParameterAxis {
pub:
	name   string
	values []ParamValue
}

// SweepConfig configures axes, execution ordering, shuffle seed, failure handling,
// resource limits, and NaN policy for constructing a `ParameterSweep`.
// Zero value fails closed.
pub struct SweepConfig {
pub:
	axes           []ParameterAxis
	order          SweepOrder
	shuffle_seed   Seed
	failure_policy SweepFailurePolicy
	limits         SweepLimits
	nan_policy     kernels.NanPolicy
}

// validate verifies axes, policies, limits, and checked Cartesian product bounds.
// Rejects an extraneous `shuffle_seed` when `order == .lexicographic`.
pub fn (c SweepConfig) validate() ! {
	c.limits.validate()!
	if c.order == .unset || c.failure_policy == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_sweep, .invalid_input, 'unset policy in SweepConfig')
	}
	if c.order == .shuffled_deterministic && !c.shuffle_seed.is_valid() {
		return errors.new_literal(err_invalid_seed, .invalid_input, 'shuffled_deterministic sweep requires valid shuffle_seed')
	}
	if c.order == .lexicographic && c.shuffle_seed.is_valid() {
		return errors.new_literal(err_invalid_sweep, .invalid_input, 'lexicographic sweep must not set shuffle_seed')
	}
	if c.axes.len == 0 {
		return errors.new_literal(err_invalid_sweep, .invalid_input, 'sweep requires at least one parameter axis')
	}
	if u64(c.axes.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'sweep axis count exceeds u32 canonical limit')
	}
	if c.axes.len > c.limits.max_axes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'axis count exceeds max_axes')
	}
	mut total := u64(1)
	for i := 0; i < c.axes.len; i++ {
		ax := c.axes[i]
		if ax.name == '' || ax.values.len == 0 {
			return errors.new_literal(err_invalid_sweep, .invalid_input, 'axis name and values must be non-empty')
		}
		if u64(ax.name.len) > max_u32_bound || u64(ax.values.len) > max_u32_bound {
			return errors.new_literal(err_overflow, .invalid_input, 'sweep axis length exceeds u32 canonical limit')
		}
		if ax.values.len > c.limits.max_values_per_axis {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'axis values exceed max_values_per_axis')
		}
		for j := i + 1; j < c.axes.len; j++ {
			if ax.name == c.axes[j].name {
				return errors.new_literal(err_duplicate_param, .conflict, 'duplicate axis name in SweepConfig')
			}
		}
		for val in ax.values {
			val.validate(c.nan_policy)!
		}
		vlen := u64(ax.values.len)
		if total > max_u64 / vlen {
			return errors.new_literal(err_overflow, .invalid_input, 'sweep Cartesian product overflow')
		}
		total *= vlen
		if total > u64(c.limits.max_trials) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sweep trial count exceeds max_trials')
		}
	}
}

// ParameterSweep owns a validated parameter grid and deterministic trial ordering.
// Replicate seeds during sweep execution derive from the canonical lexicographic
// tuple index (not execution position), so `.shuffled_deterministic` preserves
// per-tuple numeric results. Single owner; call `destroy()` idempotently.
pub struct ParameterSweep {
mut:
	order_mode   SweepOrder
	fail_policy  SweepFailurePolicy
	shuf_seed    Seed
	lims         SweepLimits
	nan_pol      kernels.NanPolicy
	owned_axes   []ParameterAxis
	trial_order  []int
	total_trials int
	initialized  bool
}

// new_parameter_sweep constructs an owned validated ParameterSweep from cfg.
pub fn new_parameter_sweep(cfg SweepConfig) !ParameterSweep {
	cfg.validate()!
	mut total := 1
	for ax in cfg.axes {
		total *= ax.values.len
	}
	mut out := ParameterSweep{}
	out.order_mode = cfg.order
	out.fail_policy = cfg.failure_policy
	out.shuf_seed = cfg.shuffle_seed
	out.lims = cfg.limits
	out.nan_pol = cfg.nan_policy
	out.total_trials = total
	out.owned_axes = []ParameterAxis{cap: cfg.axes.len}
	for ax in cfg.axes {
		mut vals := []ParamValue{cap: ax.values.len}
		for v in ax.values {
			vals << clone_param_value(v)
		}
		out.owned_axes << ParameterAxis{
			name:   clone_str(ax.name)
			values: vals
		}
	}
	out.trial_order = []int{cap: total}
	for i := 0; i < total; i++ {
		out.trial_order << i
	}
	if cfg.order == .shuffled_deterministic {
		mut rng := cfg.shuffle_seed.new_rng() or {
			out.destroy()
			return err
		}
		for i := total - 1; i > 0; i-- {
			j := int(rng.next_u64_bounded(u64(i + 1)) or {
				out.destroy()
				return err
			})
			tmp := out.trial_order[i]
			out.trial_order[i] = out.trial_order[j]
			out.trial_order[j] = tmp
		}
	}
	out.initialized = true
	return out
}

// is_valid reports whether s holds a live initialized ParameterSweep.
pub fn (s &ParameterSweep) is_valid() bool {
	return s.initialized && s.total_trials > 0
}

// trial_count returns the total number of parameter combinations in s (0 if uninitialized).
pub fn (s &ParameterSweep) trial_count() int {
	return if s.is_valid() { s.total_trials } else { 0 }
}

// trial_tuple_index_at returns the canonical lexicographic tuple ID scheduled at execution position `exec_pos`.
pub fn (s &ParameterSweep) trial_tuple_index_at(exec_pos int) !int {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized parameter sweep')
	}
	if exec_pos < 0 || exec_pos >= s.trial_order.len {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'execution position out of bounds')
	}
	return s.trial_order[exec_pos]
}

// axis_count returns the number of sweep axes (0 if uninitialized).
pub fn (s &ParameterSweep) axis_count() int {
	return if s.is_valid() { s.owned_axes.len } else { 0 }
}

// order returns the configured SweepOrder (`.unset` if uninitialized).
pub fn (s &ParameterSweep) order() SweepOrder {
	return if s.is_valid() { s.order_mode } else { .unset }
}

// failure_policy returns the configured SweepFailurePolicy (`.unset` if uninitialized).
pub fn (s &ParameterSweep) failure_policy() SweepFailurePolicy {
	return if s.is_valid() { s.fail_policy } else { .unset }
}

// destroy releases all owned axis strings, value slices, and trial orderings idempotently
// (safe on partially initialized values).
pub fn (mut s ParameterSweep) destroy() {
	unsafe {
		for i := 0; i < s.owned_axes.len; i++ {
			if s.owned_axes[i].name.len > 0 {
				s.owned_axes[i].name.free()
			}
			for j := 0; j < s.owned_axes[i].values.len; j++ {
				if s.owned_axes[i].values[j].kind == .str_val
					&& s.owned_axes[i].values[j].str_val.len > 0 {
					s.owned_axes[i].values[j].str_val.free()
				}
			}
			if s.owned_axes[i].values.cap > 0 {
				s.owned_axes[i].values.free()
			}
		}
		if s.owned_axes.cap > 0 {
			s.owned_axes.free()
		}
		if s.trial_order.cap > 0 {
			s.trial_order.free()
		}
	}
	s = ParameterSweep{}
}
