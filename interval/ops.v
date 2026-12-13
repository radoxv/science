module interval

import base.errors
import math

fn norm_zero(x f64) f64 {
	return if x == 0.0 { 0.0 } else { x }
}

fn min4(a f64, b f64, c f64, d f64) f64 {
	mut m := if a < b { a } else { b }
	if c < m {
		m = c
	}
	if d < m {
		m = d
	}
	return m
}

fn max4(a f64, b f64, c f64, d f64) f64 {
	mut m := if a > b { a } else { b }
	if c > m {
		m = c
	}
	if d > m {
		m = d
	}
	return m
}

fn make_empty_bound(policy IntervalPolicy, ovf bool, div_zero bool) Bound {
	return Bound{
		val:      empty()
		round:    policy.rounding
		stat:     .empty_domain
		ovf:      ovf
		div_zero: div_zero
		valid:    true
	}
}

fn make_bound_from_endpoints(lo_down f64, hi_up f64, lo_up f64, hi_down f64, lo_rn f64, hi_rn f64, was_inf bool, div_zero bool, policy IntervalPolicy) !Bound {
	finite_ovf := !was_inf && (!math.is_finite(lo_down) || !math.is_finite(hi_up))
	if finite_ovf && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'interval operation overflowed finite f64 range')
	}
	match policy.rounding {
		.outward {
			iv := new_extended(lo_down, hi_up)!
			stat := if finite_ovf {
				EnclosureStatus.overflow_extended
			} else if !was_inf && lo_down == lo_up && hi_down == hi_up {
				EnclosureStatus.exact
			} else {
				EnclosureStatus.enclosed
			}
			return Bound{
				val:      iv
				round:    .outward
				stat:     stat
				ovf:      finite_ovf
				div_zero: div_zero
				valid:    true
			}
		}
		.nearest {
			iv := new_extended(lo_rn, hi_rn)!
			return Bound{
				val:      iv
				round:    .nearest
				stat:     .non_enclosing
				ovf:      finite_ovf
				div_zero: div_zero
				valid:    true
			}
		}
		.inward {
			if lo_up > hi_down {
				return make_empty_bound(policy, finite_ovf, div_zero)
			}
			iv := new_extended(lo_up, hi_down)!
			return Bound{
				val:      iv
				round:    .inward
				stat:     .non_enclosing
				ovf:      finite_ovf
				div_zero: div_zero
				valid:    true
			}
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rounding mode')
		}
	}
}

fn iv_mul_down(x f64, y f64) f64 {
	if x == 0.0 || y == 0.0 {
		return 0.0
	}
	return mul_down(x, y)
}

fn iv_mul_up(x f64, y f64) f64 {
	if x == 0.0 || y == 0.0 {
		return 0.0
	}
	return mul_up(x, y)
}

fn iv_mul_rn(x f64, y f64) f64 {
	if x == 0.0 || y == 0.0 {
		return 0.0
	}
	return norm_zero(x * y)
}

// from_mid_rad constructs a verified Bound enclosing `[mid - rad, mid + rad]` (`rad >= 0`).
// Respects `policy.overflow_policy` (`.reject` -> `err_overflow`; `.saturate_inf` -> `.overflow_extended`).
pub fn from_mid_rad(mid f64, rad f64, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !math.is_finite(mid) || !math.is_finite(rad) || rad < 0.0 {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'mid and rad must be finite with rad >= 0')
	}
	lo_down := sub_down(mid, rad)
	hi_up := add_up(mid, rad)
	lo_up := sub_up(mid, rad)
	hi_down := add_down(mid, rad)
	lo_rn := norm_zero(mid - rad)
	hi_rn := norm_zero(mid + rad)
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, false,
		false, policy)
}

// midpoint returns a finite midpoint guaranteed to satisfy `iv.contains(m)` for every
// finite non-empty interval (exact identity on point intervals including subnormals).
pub fn (iv Interval) midpoint() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no midpoint')
	}
	lo_inf := math.is_inf(iv.lo_val, -1)
	hi_inf := math.is_inf(iv.hi_val, 1)
	if lo_inf && hi_inf {
		return 0.0
	}
	if lo_inf {
		return if iv.hi_val < 0.0 { iv.hi_val } else { 0.0 }
	}
	if hi_inf {
		return if iv.lo_val > 0.0 { iv.lo_val } else { 0.0 }
	}
	if iv.lo_val == iv.hi_val {
		return norm_zero(iv.lo_val)
	}
	mut m := 0.5 * iv.lo_val + 0.5 * iv.hi_val
	if m < iv.lo_val {
		m = iv.lo_val
	} else if m > iv.hi_val {
		m = iv.hi_val
	}
	return norm_zero(m)
}

// width returns the outward-rounded upper bound `hi - lo` of non-empty iv.
pub fn (iv Interval) width() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no width')
	}
	if !iv.is_bounded() {
		return math.inf(1)
	}
	return sub_up(iv.hi_val, iv.lo_val)
}

// radius returns the outward-rounded upper bound `max(mid - lo, hi - mid)` of non-empty iv.
pub fn (iv Interval) radius() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no radius')
	}
	if !iv.is_bounded() {
		return math.inf(1)
	}
	m := iv.midpoint()!
	r1 := sub_up(m, iv.lo_val)
	r2 := sub_up(iv.hi_val, m)
	return if r1 > r2 { r1 } else { r2 }
}

// mig returns the mignitude `min { |x| : x in iv }` of non-empty iv.
pub fn (iv Interval) mig() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no mignitude')
	}
	if iv.contains_zero() {
		return 0.0
	}
	a := math.abs(iv.lo_val)
	b := math.abs(iv.hi_val)
	return if a < b { a } else { b }
}

// mag returns the magnitude `max { |x| : x in iv }` of non-empty iv.
pub fn (iv Interval) mag() !f64 {
	if !iv.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.is_empty() {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no magnitude')
	}
	a := math.abs(iv.lo_val)
	b := math.abs(iv.hi_val)
	return if a > b { a } else { b }
}

// hull returns the tightest Interval containing both valid intervals a and b.
pub fn hull(a Interval, b Interval) !Interval {
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return b
	}
	if b.is_empty() {
		return a
	}
	lo := if a.lo_val < b.lo_val { a.lo_val } else { b.lo_val }
	hi := if a.hi_val > b.hi_val { a.hi_val } else { b.hi_val }
	return new_extended(lo, hi)
}

// intersect returns the exact set intersection `a ∩ b`, or `empty()` when disjoint.
pub fn intersect(a Interval, b Interval) !Interval {
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() || b.is_empty() {
		return empty()
	}
	lo := if a.lo_val > b.lo_val { a.lo_val } else { b.lo_val }
	hi := if a.hi_val < b.hi_val { a.hi_val } else { b.hi_val }
	if lo > hi {
		return empty()
	}
	return new_extended(lo, hi)
}

// neg returns the exact negation `[-hi, -lo]` (or `empty()` if a is empty).
pub fn neg(a Interval) !Interval {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return empty()
	}
	return new_extended(-a.hi_val, -a.lo_val)
}

// abs returns the exact image `{ |x| : x in a }` (or `empty()` if a is empty).
pub fn abs(a Interval) !Interval {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return empty()
	}
	if a.lo_val >= 0.0 {
		return a
	}
	if a.hi_val <= 0.0 {
		return neg(a)
	}
	neg_lo := -a.lo_val
	hi := if neg_lo > a.hi_val { neg_lo } else { a.hi_val }
	return new_extended(0.0, hi)
}

// add computes `a + b` under explicit policy.
pub fn add(a Interval, b Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() || b.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	was_inf := !a.is_bounded() || !b.is_bounded()
	lo_down := add_down(a.lo_val, b.lo_val)
	hi_up := add_up(a.hi_val, b.hi_val)
	lo_up := add_up(a.lo_val, b.lo_val)
	hi_down := add_down(a.hi_val, b.hi_val)
	lo_rn := norm_zero(a.lo_val + b.lo_val)
	hi_rn := norm_zero(a.hi_val + b.hi_val)
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

// sub computes `a - b` under explicit policy.
pub fn sub(a Interval, b Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() || b.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	was_inf := !a.is_bounded() || !b.is_bounded()
	lo_down := sub_down(a.lo_val, b.hi_val)
	hi_up := sub_up(a.hi_val, b.lo_val)
	lo_up := sub_up(a.lo_val, b.hi_val)
	hi_down := sub_down(a.hi_val, b.lo_val)
	lo_rn := norm_zero(a.lo_val - b.hi_val)
	hi_rn := norm_zero(a.hi_val - b.lo_val)
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

// mul computes `a * b` across all sign quadrants under explicit policy
// (IEEE-1788 real-set convention: `[0, 0] * entire() = [0, 0]`).
pub fn mul(a Interval, b Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() || b.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	if (a.lo_val == 0.0 && a.hi_val == 0.0) || (b.lo_val == 0.0 && b.hi_val == 0.0) {
		return make_bound_from_endpoints(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false, false, policy)
	}
	was_inf := !a.is_bounded() || !b.is_bounded()
	lo_down := min4(iv_mul_down(a.lo_val, b.lo_val), iv_mul_down(a.lo_val, b.hi_val),
		iv_mul_down(a.hi_val, b.lo_val), iv_mul_down(a.hi_val, b.hi_val))
	hi_up := max4(iv_mul_up(a.lo_val, b.lo_val), iv_mul_up(a.lo_val, b.hi_val),
		iv_mul_up(a.hi_val, b.lo_val), iv_mul_up(a.hi_val, b.hi_val))
	lo_up := min4(iv_mul_up(a.lo_val, b.lo_val), iv_mul_up(a.lo_val, b.hi_val),
		iv_mul_up(a.hi_val, b.lo_val), iv_mul_up(a.hi_val, b.hi_val))
	hi_down := max4(iv_mul_down(a.lo_val, b.lo_val), iv_mul_down(a.lo_val, b.hi_val),
		iv_mul_down(a.hi_val, b.lo_val), iv_mul_down(a.hi_val, b.hi_val))
	lo_rn := min4(iv_mul_rn(a.lo_val, b.lo_val), iv_mul_rn(a.lo_val, b.hi_val),
		iv_mul_rn(a.hi_val, b.lo_val), iv_mul_rn(a.hi_val, b.hi_val))
	hi_rn := max4(iv_mul_rn(a.lo_val, b.lo_val), iv_mul_rn(a.lo_val, b.hi_val),
		iv_mul_rn(a.hi_val, b.lo_val), iv_mul_rn(a.hi_val, b.hi_val))
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

fn scalar_div_lo(num f64, den f64, was_inf bool, policy IntervalPolicy) !(f64, bool) {
	q_down := div_down(num, den)
	q_up := div_up(num, den)
	q_rn := norm_zero(num / den)
	finite_ovf := !was_inf && (!math.is_finite(q_down) || !math.is_finite(q_up))
	if finite_ovf && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'division overflowed finite f64 range')
	}
	res := match policy.rounding {
		.outward { q_down }
		.nearest { q_rn }
		.inward { q_up }
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rounding mode')
		}
	}
	return res, finite_ovf
}

fn scalar_div_hi(num f64, den f64, was_inf bool, policy IntervalPolicy) !(f64, bool) {
	q_down := div_down(num, den)
	q_up := div_up(num, den)
	q_rn := norm_zero(num / den)
	finite_ovf := !was_inf && (!math.is_finite(q_down) || !math.is_finite(q_up))
	if finite_ovf && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'division overflowed finite f64 range')
	}
	res := match policy.rounding {
		.outward { q_up }
		.nearest { q_rn }
		.inward { q_down }
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rounding mode')
		}
	}
	return res, finite_ovf
}

fn status_for_unsplit(was_inf bool, finite_ovf bool, lo_val f64, hi_val f64, policy IntervalPolicy) EnclosureStatus {
	_ = was_inf
	_ = lo_val
	_ = hi_val
	if policy.rounding != .outward {
		return .non_enclosing
	}
	if finite_ovf {
		return .overflow_extended
	}
	return .enclosed
}

// div computes `a / b` under explicit policy (`DivZeroPolicy.reject` fails closed when `0 in b`;
// under `.extended`, `a / [0, 0]` returns `empty()` with `.empty_domain` and `0` strictly inside `b`
// returns the hull `entire()`).
pub fn div(a Interval, b Interval, policy IntervalPolicy) !Bound {
	sb := div_split(a, b, policy)!
	if sb.is_split() {
		stat := if policy.rounding == .outward {
			EnclosureStatus.enclosed
		} else {
			EnclosureStatus.non_enclosing
		}
		return Bound{
			val:      entire()
			round:    sb.round
			stat:     stat
			ovf:      sb.ovf
			div_zero: sb.div_zero
			valid:    true
		}
	}
	return Bound{
		val:      sb.first_iv
		round:    sb.round
		stat:     sb.stat
		ovf:      sb.ovf
		div_zero: sb.div_zero
		valid:    true
	}
}

fn min2_ignore_nan(a f64, b f64) f64 {
	if math.is_nan(a) {
		return b
	}
	if math.is_nan(b) {
		return a
	}
	return if a < b { a } else { b }
}

fn max2_ignore_nan(a f64, b f64) f64 {
	if math.is_nan(a) {
		return b
	}
	if math.is_nan(b) {
		return a
	}
	return if a > b { a } else { b }
}

fn min4_ignore_nan(a f64, b f64, c f64, d f64) f64 {
	return min2_ignore_nan(min2_ignore_nan(a, b), min2_ignore_nan(c, d))
}

fn max4_ignore_nan(a f64, b f64, c f64, d f64) f64 {
	return max2_ignore_nan(max2_ignore_nan(a, b), max2_ignore_nan(c, d))
}

// div_split computes IEEE-1788 extended division returning a verified `SplitBound`:
// - `DivZeroPolicy.reject` fails closed with `err_division_by_zero` whenever `0 in b`.
// - Under `.extended`: `a / [0, 0]` -> `empty()` (`.empty_domain`); endpoint zero `[0, hi]` / `[lo, 0]`
//   returns an unsplit semi-infinite `first()` with `second() == empty()`; `0` strictly inside `b`
//   with `0 not in a` returns two disjoint semi-infinite intervals (`is_split() == true`).
pub fn div_split(a Interval, b Interval, policy IntervalPolicy) !SplitBound {
	policy.validate()!
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() || b.is_empty() {
		return SplitBound{
			first_iv:  empty()
			second_iv: empty()
			split:     false
			round:     policy.rounding
			stat:      .empty_domain
			valid:     true
		}
	}
	if b.contains_zero() {
		if policy.div_zero_policy == .reject {
			return errors.new_literal(err_division_by_zero, .invalid_input, 'division by interval containing zero')
		}
		if b.lo_val == 0.0 && b.hi_val == 0.0 {
			return SplitBound{
				first_iv:  empty()
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      .empty_domain
				div_zero:  true
				valid:     true
			}
		}
		if a.contains_zero() {
			stat := if policy.rounding == .outward {
				EnclosureStatus.enclosed
			} else {
				EnclosureStatus.non_enclosing
			}
			return SplitBound{
				first_iv:  entire()
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      stat
				div_zero:  true
				valid:     true
			}
		}
		was_inf := !a.is_bounded() || !b.is_bounded()
		if b.lo_val == 0.0 {
			if a.lo_val > 0.0 {
				q_lo, ovf := scalar_div_lo(a.lo_val, b.hi_val, was_inf, policy)!
				iv := new_extended(q_lo, math.inf(1))!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_unsplit(was_inf, ovf, q_lo, math.inf(1), policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			} else {
				q_hi, ovf := scalar_div_hi(a.hi_val, b.hi_val, was_inf, policy)!
				iv := new_extended(math.inf(-1), q_hi)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_unsplit(was_inf, ovf, math.inf(-1), q_hi, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			}
		}
		if b.hi_val == 0.0 {
			if a.lo_val > 0.0 {
				q_hi, ovf := scalar_div_hi(a.lo_val, b.lo_val, was_inf, policy)!
				iv := new_extended(math.inf(-1), q_hi)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_unsplit(was_inf, ovf, math.inf(-1), q_hi, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			} else {
				q_lo, ovf := scalar_div_lo(a.hi_val, b.lo_val, was_inf, policy)!
				iv := new_extended(q_lo, math.inf(1))!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_unsplit(was_inf, ovf, q_lo, math.inf(1), policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			}
		}
		if a.lo_val > 0.0 {
			q_hi, ovf1 := scalar_div_hi(a.lo_val, b.lo_val, was_inf, policy)!
			q_lo, ovf2 := scalar_div_lo(a.lo_val, b.hi_val, was_inf, policy)!
			iv1 := new_extended(math.inf(-1), q_hi)!
			iv2 := new_extended(q_lo, math.inf(1))!
			ovf := ovf1 || ovf2
			stat := status_for_unsplit(was_inf, ovf, q_lo, q_hi, policy)
			return SplitBound{
				first_iv:  iv1
				second_iv: iv2
				split:     true
				round:     policy.rounding
				stat:      stat
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		} else {
			q_hi, ovf1 := scalar_div_hi(a.hi_val, b.hi_val, was_inf, policy)!
			q_lo, ovf2 := scalar_div_lo(a.hi_val, b.lo_val, was_inf, policy)!
			iv1 := new_extended(math.inf(-1), q_hi)!
			iv2 := new_extended(q_lo, math.inf(1))!
			ovf := ovf1 || ovf2
			stat := status_for_unsplit(was_inf, ovf, q_lo, q_hi, policy)
			return SplitBound{
				first_iv:  iv1
				second_iv: iv2
				split:     true
				round:     policy.rounding
				stat:      stat
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		}
	}

	was_inf := !a.is_bounded() || !b.is_bounded()
	lo_down := min4_ignore_nan(div_down(a.lo_val, b.lo_val), div_down(a.lo_val, b.hi_val),
		div_down(a.hi_val, b.lo_val), div_down(a.hi_val, b.hi_val))
	hi_up := max4_ignore_nan(div_up(a.lo_val, b.lo_val), div_up(a.lo_val, b.hi_val),
		div_up(a.hi_val, b.lo_val), div_up(a.hi_val, b.hi_val))
	lo_up := min4_ignore_nan(div_up(a.lo_val, b.lo_val), div_up(a.lo_val, b.hi_val),
		div_up(a.hi_val, b.lo_val), div_up(a.hi_val, b.hi_val))
	hi_down := max4_ignore_nan(div_down(a.lo_val, b.lo_val), div_down(a.lo_val, b.hi_val),
		div_down(a.hi_val, b.lo_val), div_down(a.hi_val, b.hi_val))
	lo_rn := min4_ignore_nan(norm_zero(a.lo_val / b.lo_val), norm_zero(a.lo_val / b.hi_val),
		norm_zero(a.hi_val / b.lo_val), norm_zero(a.hi_val / b.hi_val))
	hi_rn := max4_ignore_nan(norm_zero(a.lo_val / b.lo_val), norm_zero(a.lo_val / b.hi_val),
		norm_zero(a.hi_val / b.lo_val), norm_zero(a.hi_val / b.hi_val))

	bnd := make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)!
	return SplitBound{
		first_iv:  bnd.val
		second_iv: empty()
		split:     false
		round:     bnd.round
		stat:      bnd.stat
		ovf:       bnd.ovf
		div_zero:  false
		valid:     true
	}
}

// square computes the tight enclosure of `{ x^2 : x in a }` (tighter than `mul(a, a)` when `0 in a`).
pub fn square(a Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	was_inf := !a.is_bounded()
	mut lo_src := 0.0
	mut hi_src := 0.0
	if a.contains_zero() {
		lo_src = 0.0
		abs_lo := math.abs(a.lo_val)
		abs_hi := math.abs(a.hi_val)
		hi_src = if abs_lo > abs_hi { abs_lo } else { abs_hi }
	} else if a.lo_val > 0.0 {
		lo_src = a.lo_val
		hi_src = a.hi_val
	} else {
		lo_src = -a.hi_val
		hi_src = -a.lo_val
	}
	lo_down := mul_down(lo_src, lo_src)
	hi_up := mul_up(hi_src, hi_src)
	lo_up := mul_up(lo_src, lo_src)
	hi_down := mul_down(hi_src, hi_src)
	lo_rn := norm_zero(lo_src * lo_src)
	hi_rn := norm_zero(hi_src * hi_src)
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

// sqrt computes the enclosure of `{ sqrt(x) : x in a }`, failing closed with `err_domain_error`
// whenever `lo < 0.0` (partial or full negative domain).
pub fn sqrt(a Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	if a.lo_val < 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'sqrt domain contains negative values')
	}
	was_inf := !a.is_bounded()
	lo_down := sqrt_down(a.lo_val)
	hi_up := sqrt_up(a.hi_val)
	lo_up := sqrt_up(a.lo_val)
	hi_down := sqrt_down(a.hi_val)
	lo_rn := norm_zero(math.sqrt(a.lo_val))
	hi_rn := norm_zero(math.sqrt(a.hi_val))
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

fn pow_pos_down(x f64, n u64) f64 {
	if n == 0 {
		return 1.0
	}
	if x == 0.0 {
		return 0.0
	}
	mut res := 1.0
	mut base := x
	mut exp := n
	for exp > 0 {
		if (exp & 1) != 0 {
			res = mul_down(res, base)
		}
		exp >>= 1
		if exp > 0 {
			base = mul_down(base, base)
		}
	}
	return res
}

fn pow_pos_up(x f64, n u64) f64 {
	if n == 0 {
		return 1.0
	}
	if x == 0.0 {
		return 0.0
	}
	mut res := 1.0
	mut base := x
	mut exp := n
	for exp > 0 {
		if (exp & 1) != 0 {
			res = mul_up(res, base)
		}
		exp >>= 1
		if exp > 0 {
			base = mul_up(base, base)
		}
	}
	return res
}

fn pow_pos_rn(x f64, n u64) f64 {
	if n == 0 {
		return 1.0
	}
	if x == 0.0 {
		return 0.0
	}
	mut res := 1.0
	mut base := x
	mut exp := n
	for exp > 0 {
		if (exp & 1) != 0 {
			res = norm_zero(res * base)
		}
		exp >>= 1
		if exp > 0 {
			base = norm_zero(base * base)
		}
	}
	return res
}

fn pow_signed_down(x f64, n u64) f64 {
	if x >= 0.0 {
		return pow_pos_down(x, n)
	}
	if (n & 1) == 0 {
		return pow_pos_down(-x, n)
	}
	return -pow_pos_up(-x, n)
}

fn pow_signed_up(x f64, n u64) f64 {
	if x >= 0.0 {
		return pow_pos_up(x, n)
	}
	if (n & 1) == 0 {
		return pow_pos_up(-x, n)
	}
	return -pow_pos_down(-x, n)
}

fn pow_signed_rn(x f64, n u64) f64 {
	if x >= 0.0 {
		return pow_pos_rn(x, n)
	}
	if (n & 1) == 0 {
		return pow_pos_rn(-x, n)
	}
	return -pow_pos_rn(-x, n)
}

fn pow_uint(a Interval, exp_mag u64, policy IntervalPolicy) !Bound {
	if exp_mag == 0 {
		return make_bound_from_endpoints(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, false, false,
			policy)
	}
	if exp_mag == 1 {
		return make_bound_from_endpoints(a.lo_val, a.hi_val, a.lo_val, a.hi_val, a.lo_val,
			a.hi_val, !a.is_bounded(), false, policy)
	}
	was_inf := !a.is_bounded()
	if (exp_mag & 1) == 0 {
		mut lo_src := 0.0
		mut hi_src := 0.0
		if a.contains_zero() {
			lo_src = 0.0
			abs_lo := math.abs(a.lo_val)
			abs_hi := math.abs(a.hi_val)
			hi_src = if abs_lo > abs_hi { abs_lo } else { abs_hi }
		} else if a.lo_val > 0.0 {
			lo_src = a.lo_val
			hi_src = a.hi_val
		} else {
			lo_src = -a.hi_val
			hi_src = -a.lo_val
		}
		lo_down := pow_pos_down(lo_src, exp_mag)
		hi_up := pow_pos_up(hi_src, exp_mag)
		lo_up := pow_pos_up(lo_src, exp_mag)
		hi_down := pow_pos_down(hi_src, exp_mag)
		lo_rn := pow_pos_rn(lo_src, exp_mag)
		hi_rn := pow_pos_rn(hi_src, exp_mag)
		return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn,
			was_inf, false, policy)
	}
	lo_down := pow_signed_down(a.lo_val, exp_mag)
	hi_up := pow_signed_up(a.hi_val, exp_mag)
	lo_up := pow_signed_up(a.lo_val, exp_mag)
	hi_down := pow_signed_down(a.hi_val, exp_mag)
	lo_rn := pow_signed_rn(a.lo_val, exp_mag)
	hi_rn := pow_signed_rn(a.hi_val, exp_mag)
	return make_bound_from_endpoints(lo_down, hi_up, lo_up, hi_down, lo_rn, hi_rn, was_inf,
		false, policy)
}

// pow_int computes the tight enclosure of `{ x^n : x in a }` for integer exponent `n`.
// Fails closed with `err_domain_error` on `0^0`, and honors `policy.div_zero_policy`
// for negative `n` when `0 in a` (`err_division_by_zero` under `.reject`).
pub fn pow_int(a Interval, n int, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if a.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	if n == 0 {
		if a.contains_zero() {
			return errors.new_literal(err_domain_error, .invalid_input, '0^0 is undefined')
		}
		return make_bound_from_endpoints(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, false, false,
			policy)
	}
	exp_mag := if n < 0 { u64(-(i64(n) + 1)) + u64(1) } else { u64(n) }
	if n < 0 {
		if a.contains_zero() && policy.div_zero_policy == .reject {
			return errors.new_literal(err_division_by_zero, .invalid_input, 'negative power of interval containing zero')
		}
		one := point(1.0)!
		if a.contains_zero() {
			pos := pow_uint(a, exp_mag, policy)!
			res := div(one, pos.interval(), policy)!
			ovf := pos.ovf || res.ovf
			div_zero := pos.div_zero || res.div_zero
			mut stat := res.stat
			if policy.rounding == .outward {
				if ovf {
					stat = .overflow_extended
				} else if pos.stat == .exact && res.stat == .exact {
					stat = .exact
				} else {
					stat = .enclosed
				}
			}
			return Bound{
				val:      res.val
				round:    res.round
				stat:     stat
				ovf:      ovf
				div_zero: div_zero
				valid:    true
			}
		}
		recip := div(one, a, policy)!
		res := pow_uint(recip.interval(), exp_mag, policy)!
		ovf := recip.ovf || res.ovf
		div_zero := recip.div_zero || res.div_zero
		mut stat := res.stat
		if policy.rounding == .outward {
			if ovf {
				stat = .overflow_extended
			} else if recip.stat == .exact && res.stat == .exact {
				stat = .exact
			} else {
				stat = .enclosed
			}
		}
		return Bound{
			val:      res.val
			round:    res.round
			stat:     stat
			ovf:      ovf
			div_zero: div_zero
			valid:    true
		}
	}
	return pow_uint(a, exp_mag, policy)
}

// dot computes the verified interval inner product `sum_i a[i] * b[i]`.
pub fn dot(a []Interval, b []Interval, policy IntervalPolicy) !Bound {
	policy.validate()!
	if a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'mismatched slice lengths in dot')
	}
	for i := 0; i < a.len; i++ {
		if !a[i].is_valid() || !b[i].is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval in dot')
		}
	}
	for i := 0; i < a.len; i++ {
		if a[i].is_empty() || b[i].is_empty() {
			return make_empty_bound(policy, false, false)
		}
	}
	mut acc := make_bound_from_endpoints(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false, false,
		policy)!
	mut any_ovf := false
	mut all_exact := acc.stat == .exact
	for i := 0; i < a.len; i++ {
		prod := mul(a[i], b[i], policy)!
		if prod.ovf {
			any_ovf = true
		}
		if prod.stat != .exact {
			all_exact = false
		}
		acc = add(acc.val, prod.val, policy)!
		if acc.ovf {
			any_ovf = true
		}
		if acc.stat != .exact {
			all_exact = false
		}
		if acc.val.is_empty() {
			return make_empty_bound(policy, any_ovf, false)
		}
	}
	mut stat := acc.stat
	if policy.rounding == .outward {
		if any_ovf {
			stat = .overflow_extended
		} else if all_exact {
			stat = .exact
		} else {
			stat = .enclosed
		}
	}
	return Bound{
		val:      acc.val
		round:    acc.round
		stat:     stat
		ovf:      any_ovf
		div_zero: false
		valid:    true
	}
}

// newton_step performs one interval Newton contraction step `x ∩ (mid - f_mid / df)`
// returning a `Bound` that preserves `policy.rounding` and strictly honors `policy.div_zero_policy`
// (rejecting `0 in df` under `.reject`, or splitting and taking the hull of intersections with `x` under `.extended`).
pub fn newton_step(f_mid Interval, df Interval, x Interval, mid f64, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !f_mid.is_valid() || !df.is_valid() || !x.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval in newton_step')
	}
	if !math.is_finite(mid) {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'mid must be finite in newton_step')
	}
	if x.is_empty() || f_mid.is_empty() || df.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	q := div_split(f_mid, df, policy)!
	mid_iv := point(mid)!
	if !q.is_split() {
		if q.first_iv.is_empty() {
			return make_empty_bound(policy, q.ovf, q.div_zero)
		}
		shifted := sub(mid_iv, q.first_iv, policy)!
		inter := intersect(x, shifted.val)!
		if inter.is_empty() {
			return make_empty_bound(policy, q.ovf || shifted.ovf, q.div_zero)
		}
		ovf := q.ovf || shifted.ovf
		stat := if policy.rounding == .outward {
			if ovf {
				EnclosureStatus.overflow_extended
			} else if shifted.stat == .exact && q.stat == .exact {
				EnclosureStatus.exact
			} else {
				EnclosureStatus.enclosed
			}
		} else {
			EnclosureStatus.non_enclosing
		}
		return Bound{
			val:      inter
			round:    policy.rounding
			stat:     stat
			ovf:      ovf
			div_zero: q.div_zero
			valid:    true
		}
	}
	s1 := sub(mid_iv, q.first_iv, policy)!
	s2 := sub(mid_iv, q.second_iv, policy)!
	i1 := intersect(x, s1.val)!
	i2 := intersect(x, s2.val)!
	inter := hull(i1, i2)!
	ovf := q.ovf || s1.ovf || s2.ovf
	if inter.is_empty() {
		return make_empty_bound(policy, ovf, true)
	}
	stat := if policy.rounding == .outward {
		if ovf { EnclosureStatus.overflow_extended } else { EnclosureStatus.enclosed }
	} else {
		EnclosureStatus.non_enclosing
	}
	return Bound{
		val:      inter
		round:    policy.rounding
		stat:     stat
		ovf:      ovf
		div_zero: true
		valid:    true
	}
}
