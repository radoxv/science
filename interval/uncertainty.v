module interval

import base.errors

// UncertaintyMethod explicitly distinguishes worst-case enclosing interval bounds
// from non-enclosing local first-order and RSS heuristics. Never conflates deterministic
// propagation methods with probabilistic error distributions. Zero value `.unset` fails closed.
pub enum UncertaintyMethod {
	unset
	worst_case_interval
	linear_first_order
	quadrature_rss
}

// Uncertainty carries a finite nominal value, non-negative lower/upper half-bounds,
// and an explicit UncertaintyMethod. Zero value `Uncertainty{}` fails closed.
// Pure value type (0 heap allocations).
pub struct Uncertainty {
	nom         f64
	minus_err   f64
	plus_err    f64
	meth        UncertaintyMethod
	initialized bool
}

// new_uncertainty_symmetric constructs a validated Uncertainty `nominal +/- half_width` under method.
pub fn new_uncertainty_symmetric(nominal f64, half_width f64, method UncertaintyMethod) !Uncertainty {
	_ = nominal
	_ = half_width
	_ = method
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// new_uncertainty_asymmetric constructs a validated Uncertainty `[nominal - minus_err, nominal + plus_err]`
// with non-negative `minus_err` and `plus_err` under method.
pub fn new_uncertainty_asymmetric(nominal f64, minus_err f64, plus_err f64, method UncertaintyMethod) !Uncertainty {
	_ = nominal
	_ = minus_err
	_ = plus_err
	_ = method
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// uncertainty_from_interval converts a bounded non-empty Interval into a `.worst_case_interval` Uncertainty.
pub fn uncertainty_from_interval(iv Interval) !Uncertainty {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether u holds a validated Uncertainty.
pub fn (u Uncertainty) is_valid() bool {
	return u.initialized && u.meth != .unset
}

// is_enclosing reports true only when u uses `.worst_case_interval`.
pub fn (u Uncertainty) is_enclosing() bool {
	return u.is_valid() && u.meth == .worst_case_interval
}

// method returns the explicit UncertaintyMethod of u (`.unset` if uninitialized).
pub fn (u Uncertainty) method() UncertaintyMethod {
	return if u.is_valid() { u.meth } else { .unset }
}

// nominal returns the nominal central value (0.0 if uninitialized).
pub fn (u Uncertainty) nominal() f64 {
	return if u.is_valid() { u.nom } else { 0.0 }
}

// lower_bound returns the non-negative downward error margin (0.0 if uninitialized).
pub fn (u Uncertainty) lower_bound() f64 {
	return if u.is_valid() { u.minus_err } else { 0.0 }
}

// upper_bound returns the non-negative upward error margin (0.0 if uninitialized).
pub fn (u Uncertainty) upper_bound() f64 {
	return if u.is_valid() { u.plus_err } else { 0.0 }
}

// to_interval converts u into a guaranteed enclosing Interval using outward rounding
// under explicit `overflow_policy`. Fails closed with `err_method_mismatch` when
// `u.method() != .worst_case_interval`.
pub fn (u Uncertainty) to_interval(overflow_policy OverflowPolicy) !Interval {
	if overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	if !u.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.meth != .worst_case_interval {
		return errors.new_literal(err_method_mismatch, .conflict, 'non-enclosing uncertainty cannot convert to guaranteed interval')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// combine_add propagates uncertainty through `u + other` under explicit `overflow_policy`
// (requires matching methods; preserves distinct asymmetric lower/upper margins).
pub fn (u Uncertainty) combine_add(other Uncertainty, overflow_policy OverflowPolicy) !Uncertainty {
	if overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	if !u.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.meth != other.meth {
		return errors.new_literal(err_method_mismatch, .conflict, 'cannot combine mismatched uncertainty methods')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// combine_sub propagates uncertainty through `u - other` under explicit `overflow_policy`
// (requires matching methods; swaps `other`'s lower/upper margins before combining).
pub fn (u Uncertainty) combine_sub(other Uncertainty, overflow_policy OverflowPolicy) !Uncertainty {
	if overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	if !u.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.meth != other.meth {
		return errors.new_literal(err_method_mismatch, .conflict, 'cannot combine mismatched uncertainty methods')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// combine_mul propagates uncertainty through `u * other` under explicit `overflow_policy`
// (requires matching methods; handles zero-crossing products soundly for `.worst_case_interval`).
pub fn (u Uncertainty) combine_mul(other Uncertainty, overflow_policy OverflowPolicy) !Uncertainty {
	if overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	if !u.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized uncertainty')
	}
	if u.meth != other.meth {
		return errors.new_literal(err_method_mismatch, .conflict, 'cannot combine mismatched uncertainty methods')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// propagate_linear propagates first-order sensitivities `partials` over `inputs`
// around `nominal` using explicit `method` (`.linear_first_order` or `.quadrature_rss` only —
// fails closed with `err_method_mismatch` if `method == .worst_case_interval` because
// linearization never guarantees enclosure). Negative partials swap lower/upper margins.
pub fn propagate_linear(nominal f64, partials []f64, inputs []Uncertainty, method UncertaintyMethod, overflow_policy OverflowPolicy) !Uncertainty {
	_ = nominal
	_ = partials
	_ = inputs
	if method == .unset || overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset method or overflow policy')
	}
	if method == .worst_case_interval {
		return errors.new_literal(err_method_mismatch, .conflict, 'linear propagation cannot produce worst_case_interval enclosure')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
