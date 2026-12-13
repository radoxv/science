module interval

import base.errors
import math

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

fn unc_norm_zero(x f64) f64 {
	return if x == 0.0 { 0.0 } else { x }
}

fn unc_check_overflow(x f64, method UncertaintyMethod, overflow_policy OverflowPolicy) !f64 {
	if math.is_finite(x) {
		return unc_norm_zero(x)
	}
	if overflow_policy == .reject || method == .worst_case_interval {
		return errors.new_literal(err_overflow, .invalid_input, 'uncertainty propagation overflowed finite f64 range')
	}
	max_val := math.f64_from_bits(max_f64_bits)
	return if x < 0.0 { -max_val } else { max_val }
}

// new_uncertainty_symmetric constructs a validated Uncertainty `nominal +/- half_width` under method.
pub fn new_uncertainty_symmetric(nominal f64, half_width f64, method UncertaintyMethod) !Uncertainty {
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset uncertainty method')
	}
	if !math.is_finite(nominal) || !math.is_finite(half_width) || half_width < 0.0 {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'nominal and half_width must be finite with half_width >= 0')
	}
	hw := unc_norm_zero(half_width)
	return Uncertainty{
		nom:         unc_norm_zero(nominal)
		minus_err:   hw
		plus_err:    hw
		meth:        method
		initialized: true
	}
}

// new_uncertainty_asymmetric constructs a validated Uncertainty `[nominal - minus_err, nominal + plus_err]`
// with non-negative `minus_err` and `plus_err` under method.
pub fn new_uncertainty_asymmetric(nominal f64, minus_err f64, plus_err f64, method UncertaintyMethod) !Uncertainty {
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset uncertainty method')
	}
	if !math.is_finite(nominal) || !math.is_finite(minus_err) || !math.is_finite(plus_err)
		|| minus_err < 0.0 || plus_err < 0.0 {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'nominal and error margins must be finite and non-negative')
	}
	return Uncertainty{
		nom:         unc_norm_zero(nominal)
		minus_err:   unc_norm_zero(minus_err)
		plus_err:    unc_norm_zero(plus_err)
		meth:        method
		initialized: true
	}
}

// uncertainty_from_interval converts a bounded non-empty Interval into a `.worst_case_interval` Uncertainty.
pub fn uncertainty_from_interval(iv Interval) !Uncertainty {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval cannot convert to uncertainty')
	}
	if !iv.is_bounded() {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'unbounded interval cannot convert to finite uncertainty')
	}
	mid := iv.midpoint()!
	minus_err := sub_up(mid, iv.lo_val)
	plus_err := sub_up(iv.hi_val, mid)
	if !math.is_finite(minus_err) || !math.is_finite(plus_err) {
		return errors.new_literal(err_overflow, .invalid_input, 'interval width exceeds finite uncertainty margin')
	}
	return new_uncertainty_asymmetric(mid, minus_err, plus_err, .worst_case_interval)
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
	lo := sub_down(u.nom, u.minus_err)
	hi := add_up(u.nom, u.plus_err)
	if (!math.is_finite(lo) || !math.is_finite(hi)) && overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'uncertainty to_interval overflowed finite f64 range')
	}
	return new_extended(lo, hi)
}

fn combine_margins(m1 f64, p1 f64, m2 f64, p2 f64, method UncertaintyMethod, overflow_policy OverflowPolicy) !(f64, f64) {
	mut m := 0.0
	mut p := 0.0
	if method == .quadrature_rss {
		m = math.hypot(m1, m2)
		p = math.hypot(p1, p2)
	} else {
		m = add_up(m1, m2)
		p = add_up(p1, p2)
	}
	m_out := unc_check_overflow(m, method, overflow_policy)!
	p_out := unc_check_overflow(p, method, overflow_policy)!
	return m_out, p_out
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
	if u.meth == .worst_case_interval {
		a_iv := u.to_interval(.reject)!
		b_iv := other.to_interval(.reject)!
		res := add(a_iv, b_iv, strict_outward_policy())!
		nom := u.nom + other.nom
		if !math.is_finite(nom) {
			return errors.new_literal(err_overflow, .invalid_input, 'uncertainty propagation overflowed finite f64 range')
		}
		lo := res.interval().lo()!
		hi := res.interval().hi()!
		mut m := sub_up(nom, lo)
		mut p := sub_up(hi, nom)
		if m < 0.0 {
			m = 0.0
		}
		if p < 0.0 {
			p = 0.0
		}
		if !math.is_finite(m) || !math.is_finite(p) {
			return errors.new_literal(err_overflow, .invalid_input, 'uncertainty propagation overflowed finite f64 range')
		}
		return new_uncertainty_asymmetric(nom, m, p, .worst_case_interval)
	}
	nom := unc_check_overflow(u.nom + other.nom, u.meth, overflow_policy)!
	m_out, p_out := combine_margins(u.minus_err, u.plus_err, other.minus_err, other.plus_err,
		u.meth, overflow_policy)!
	return new_uncertainty_asymmetric(nom, m_out, p_out, u.meth)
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
	if u.meth == .worst_case_interval {
		a_iv := u.to_interval(.reject)!
		b_iv := other.to_interval(.reject)!
		res := sub(a_iv, b_iv, strict_outward_policy())!
		nom := u.nom - other.nom
		if !math.is_finite(nom) {
			return errors.new_literal(err_overflow, .invalid_input, 'uncertainty propagation overflowed finite f64 range')
		}
		lo := res.interval().lo()!
		hi := res.interval().hi()!
		mut m := sub_up(nom, lo)
		mut p := sub_up(hi, nom)
		if m < 0.0 {
			m = 0.0
		}
		if p < 0.0 {
			p = 0.0
		}
		if !math.is_finite(m) || !math.is_finite(p) {
			return errors.new_literal(err_overflow, .invalid_input, 'uncertainty propagation overflowed finite f64 range')
		}
		return new_uncertainty_asymmetric(nom, m, p, .worst_case_interval)
	}
	nom := unc_check_overflow(u.nom - other.nom, u.meth, overflow_policy)!
	m_out, p_out := combine_margins(u.minus_err, u.plus_err, other.plus_err, other.minus_err,
		u.meth, overflow_policy)!
	return new_uncertainty_asymmetric(nom, m_out, p_out, u.meth)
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
	nom := unc_check_overflow(u.nom * other.nom, u.meth, overflow_policy)!
	if u.meth == .worst_case_interval {
		iv_u := u.to_interval(overflow_policy)!
		iv_o := other.to_interval(overflow_policy)!
		pol := IntervalPolicy{
			rounding:        .outward
			overflow_policy: overflow_policy
			div_zero_policy: .reject
		}
		prod := mul(iv_u, iv_o, pol)!
		p_iv := prod.interval()
		mut m := sub_up(nom, p_iv.lo()!)
		mut p := sub_up(p_iv.hi()!, nom)
		if m < 0.0 {
			m = 0.0
		}
		if p < 0.0 {
			p = 0.0
		}
		m_out := unc_check_overflow(m, .worst_case_interval, overflow_policy)!
		p_out := unc_check_overflow(p, .worst_case_interval, overflow_policy)!
		return new_uncertainty_asymmetric(nom, m_out, p_out, .worst_case_interval)
	}
	mut dm1 := 0.0
	mut dp1 := 0.0
	if other.nom >= 0.0 {
		dm1 = mul_up(other.nom, u.minus_err)
		dp1 = mul_up(other.nom, u.plus_err)
	} else {
		dm1 = mul_up(-other.nom, u.plus_err)
		dp1 = mul_up(-other.nom, u.minus_err)
	}
	mut dm2 := 0.0
	mut dp2 := 0.0
	if u.nom >= 0.0 {
		dm2 = mul_up(u.nom, other.minus_err)
		dp2 = mul_up(u.nom, other.plus_err)
	} else {
		dm2 = mul_up(-u.nom, other.plus_err)
		dp2 = mul_up(-u.nom, other.minus_err)
	}
	m_out, p_out := combine_margins(dm1, dp1, dm2, dp2, u.meth, overflow_policy)!
	return new_uncertainty_asymmetric(nom, m_out, p_out, u.meth)
}

// propagate_linear propagates first-order sensitivities `partials` over `inputs`
// around `nominal` using explicit `method` (`.linear_first_order` or `.quadrature_rss` only —
// fails closed with `err_method_mismatch` if `method == .worst_case_interval` because
// linearization never guarantees enclosure). Negative partials swap lower/upper margins.
pub fn propagate_linear(nominal f64, partials []f64, inputs []Uncertainty, method UncertaintyMethod, overflow_policy OverflowPolicy) !Uncertainty {
	if method == .unset || overflow_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset method or overflow policy')
	}
	if method == .worst_case_interval {
		return errors.new_literal(err_method_mismatch, .conflict, 'linear propagation cannot produce worst_case_interval enclosure')
	}
	if !math.is_finite(nominal) {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'nominal must be finite')
	}
	if partials.len != inputs.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'partials and inputs length mismatch')
	}
	for i := 0; i < partials.len; i++ {
		if !math.is_finite(partials[i]) {
			return errors.new_literal(err_invalid_bounds, .invalid_input, 'partial derivative must be finite')
		}
		if !inputs[i].is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized input uncertainty')
		}
	}
	mut minus_acc := 0.0
	mut plus_acc := 0.0
	for i := 0; i < partials.len; i++ {
		p := partials[i]
		inp := inputs[i]
		mut dm := 0.0
		mut dp := 0.0
		if p >= 0.0 {
			dm = mul_up(p, inp.minus_err)
			dp = mul_up(p, inp.plus_err)
		} else {
			dm = mul_up(-p, inp.plus_err)
			dp = mul_up(-p, inp.minus_err)
		}
		if method == .quadrature_rss {
			minus_acc = math.hypot(minus_acc, dm)
			plus_acc = math.hypot(plus_acc, dp)
		} else {
			minus_acc = add_up(minus_acc, dm)
			plus_acc = add_up(plus_acc, dp)
		}
	}
	m_out := unc_check_overflow(minus_acc, method, overflow_policy)!
	p_out := unc_check_overflow(plus_acc, method, overflow_policy)!
	return new_uncertainty_asymmetric(nominal, m_out, p_out, method)
}
