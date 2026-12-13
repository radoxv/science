module interval

import base.errors
import math

fn norm_zero(x f64) f64 {
	return if x == 0.0 { 0.0 } else { x }
}

// scalar_bucket orders valid ScalarResult values along the extended real line:
// 0 = genuine -Inf, 1 = negative finite overflow (< -max_f64), 2 = finite,
// 3 = positive finite overflow (> +max_f64), 4 = genuine +Inf.
fn scalar_bucket(r ScalarResult) int {
	if math.is_inf(r.down, -1) {
		return if r.overflow { 1 } else { 0 }
	}
	if math.is_inf(r.up, 1) {
		return if r.overflow { 3 } else { 4 }
	}
	return 2
}

fn min2_scalar(a ScalarResult, b ScalarResult) ScalarResult {
	if math.is_nan(a.down) {
		return b
	}
	if math.is_nan(b.down) {
		return a
	}
	ba := scalar_bucket(a)
	bb := scalar_bucket(b)
	if ba < bb {
		return a
	}
	if bb < ba {
		return b
	}
	return ScalarResult{
		down:     if a.down < b.down { a.down } else { b.down }
		up:       if a.up < b.up { a.up } else { b.up }
		rn:       if a.rn < b.rn { a.rn } else { b.rn }
		overflow: a.overflow
	}
}

fn max2_scalar(a ScalarResult, b ScalarResult) ScalarResult {
	if math.is_nan(a.down) {
		return b
	}
	if math.is_nan(b.down) {
		return a
	}
	ba := scalar_bucket(a)
	bb := scalar_bucket(b)
	if ba > bb {
		return a
	}
	if bb > ba {
		return b
	}
	return ScalarResult{
		down:     if a.down > b.down { a.down } else { b.down }
		up:       if a.up > b.up { a.up } else { b.up }
		rn:       if a.rn > b.rn { a.rn } else { b.rn }
		overflow: a.overflow
	}
}

fn min4_scalar(a ScalarResult, b ScalarResult, c ScalarResult, d ScalarResult) ScalarResult {
	return min2_scalar(min2_scalar(a, b), min2_scalar(c, d))
}

fn max4_scalar(a ScalarResult, b ScalarResult, c ScalarResult, d ScalarResult) ScalarResult {
	return max2_scalar(max2_scalar(a, b), max2_scalar(c, d))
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

fn make_bound_from_scalar(lo ScalarResult, hi ScalarResult, inputs_bounded bool, div_zero bool, policy IntervalPolicy) !Bound {
	finite_ovf := lo.overflow || hi.overflow
	if finite_ovf && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'interval operation overflowed finite f64 range')
	}
	max_f := math.f64_from_bits(max_f64_bits)
	match policy.rounding {
		.outward {
			iv := new_extended(lo.down, hi.up)!
			stat := if finite_ovf {
				EnclosureStatus.overflow_extended
			} else if inputs_bounded && lo.down == lo.up && hi.down == hi.up {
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
			lo_val := if math.is_inf(lo.rn, 1) { max_f } else { lo.rn }
			hi_val := if math.is_inf(hi.rn, -1) { -max_f } else { hi.rn }
			iv := new_extended(lo_val, hi_val)!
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
			if lo.up > hi.down || math.is_inf(lo.up, 1) || math.is_inf(hi.down, -1) {
				return make_empty_bound(policy, finite_ovf, div_zero)
			}
			iv := new_extended(lo.up, hi.down)!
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

fn iv_mul_rounded(x f64, y f64) ScalarResult {
	if x == 0.0 || y == 0.0 {
		return ScalarResult{}
	}
	return mul_rounded(x, y)
}

// from_mid_rad constructs a verified Bound enclosing `[mid - rad, mid + rad]` (`rad >= 0`).
// Respects `policy.overflow_policy` (`.reject` -> `err_overflow`; `.saturate_inf` -> `.overflow_extended`).
pub fn from_mid_rad(mid f64, rad f64, policy IntervalPolicy) !Bound {
	policy.validate()!
	if !math.is_finite(mid) || !math.is_finite(rad) || rad < 0.0 {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'mid and rad must be finite with rad >= 0')
	}
	lo := sub_rounded(mid, rad)
	hi := add_rounded(mid, rad)
	return make_bound_from_scalar(lo, hi, true, false, policy)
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
	lo := add_rounded(a.lo_val, b.lo_val)
	hi := add_rounded(a.hi_val, b.hi_val)
	return make_bound_from_scalar(lo, hi, a.is_bounded() && b.is_bounded(), false, policy)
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
	lo := sub_rounded(a.lo_val, b.hi_val)
	hi := sub_rounded(a.hi_val, b.lo_val)
	return make_bound_from_scalar(lo, hi, a.is_bounded() && b.is_bounded(), false, policy)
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
		z := ScalarResult{}
		return make_bound_from_scalar(z, z, true, false, policy)
	}
	c0 := iv_mul_rounded(a.lo_val, b.lo_val)
	c1 := iv_mul_rounded(a.lo_val, b.hi_val)
	c2 := iv_mul_rounded(a.hi_val, b.lo_val)
	c3 := iv_mul_rounded(a.hi_val, b.hi_val)
	lo := min4_scalar(c0, c1, c2, c3)
	hi := max4_scalar(c0, c1, c2, c3)
	return make_bound_from_scalar(lo, hi, a.is_bounded() && b.is_bounded(), false, policy)
}

fn ray_upper_from_scalar(q ScalarResult, policy IntervalPolicy) !(Interval, bool) {
	if q.overflow && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'interval operation overflowed finite f64 range')
	}
	max_f := math.f64_from_bits(max_f64_bits)
	match policy.rounding {
		.outward {
			iv := new_extended(q.down, math.inf(1))!
			return iv, q.overflow
		}
		.nearest {
			q_lo := if math.is_inf(q.rn, 1) { max_f } else { q.rn }
			iv := new_extended(q_lo, math.inf(1))!
			return iv, q.overflow
		}
		.inward {
			if math.is_inf(q.up, 1) {
				return empty(), q.overflow
			}
			iv := new_extended(q.up, math.inf(1))!
			return iv, q.overflow
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rounding mode')
		}
	}
}

fn ray_lower_from_scalar(q ScalarResult, policy IntervalPolicy) !(Interval, bool) {
	if q.overflow && policy.overflow_policy == .reject {
		return errors.new_literal(err_overflow, .invalid_input, 'interval operation overflowed finite f64 range')
	}
	max_f := math.f64_from_bits(max_f64_bits)
	match policy.rounding {
		.outward {
			iv := new_extended(math.inf(-1), q.up)!
			return iv, q.overflow
		}
		.nearest {
			q_hi := if math.is_inf(q.rn, -1) { -max_f } else { q.rn }
			iv := new_extended(math.inf(-1), q_hi)!
			return iv, q.overflow
		}
		.inward {
			if math.is_inf(q.down, -1) {
				return empty(), q.overflow
			}
			iv := new_extended(math.inf(-1), q.down)!
			return iv, q.overflow
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rounding mode')
		}
	}
}

fn scalar_div_ray_upper(num f64, den f64, policy IntervalPolicy) !(Interval, bool) {
	return ray_upper_from_scalar(div_rounded(num, den), policy)
}

fn scalar_div_ray_lower(num f64, den f64, policy IntervalPolicy) !(Interval, bool) {
	return ray_lower_from_scalar(div_rounded(num, den), policy)
}

fn status_for_div_zero_ray(iv Interval, finite_ovf bool, policy IntervalPolicy) EnclosureStatus {
	if iv.is_empty() {
		return .empty_domain
	}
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
			if sb.ovf { EnclosureStatus.overflow_extended } else { EnclosureStatus.enclosed }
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
		if b.lo_val == 0.0 {
			if a.lo_val > 0.0 {
				iv, ovf := scalar_div_ray_upper(a.lo_val, b.hi_val, policy)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_div_zero_ray(iv, ovf, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			} else {
				iv, ovf := scalar_div_ray_lower(a.hi_val, b.hi_val, policy)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_div_zero_ray(iv, ovf, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			}
		}
		if b.hi_val == 0.0 {
			if a.lo_val > 0.0 {
				iv, ovf := scalar_div_ray_lower(a.lo_val, b.lo_val, policy)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_div_zero_ray(iv, ovf, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			} else {
				iv, ovf := scalar_div_ray_upper(a.hi_val, b.lo_val, policy)!
				return SplitBound{
					first_iv:  iv
					second_iv: empty()
					split:     false
					round:     policy.rounding
					stat:      status_for_div_zero_ray(iv, ovf, policy)
					ovf:       ovf
					div_zero:  true
					valid:     true
				}
			}
		}
		iv1, ovf1 := if a.lo_val > 0.0 {
			scalar_div_ray_lower(a.lo_val, b.lo_val, policy)!
		} else {
			scalar_div_ray_lower(a.hi_val, b.hi_val, policy)!
		}
		iv2, ovf2 := if a.lo_val > 0.0 {
			scalar_div_ray_upper(a.lo_val, b.hi_val, policy)!
		} else {
			scalar_div_ray_upper(a.hi_val, b.lo_val, policy)!
		}
		ovf := ovf1 || ovf2
		if iv1.is_empty() && iv2.is_empty() {
			return SplitBound{
				first_iv:  empty()
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      .empty_domain
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		}
		if iv1.is_empty() {
			return SplitBound{
				first_iv:  iv2
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      status_for_div_zero_ray(iv2, ovf, policy)
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		}
		if iv2.is_empty() {
			return SplitBound{
				first_iv:  iv1
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      status_for_div_zero_ray(iv1, ovf, policy)
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		}
		if iv1.overlaps(iv2) {
			return SplitBound{
				first_iv:  entire()
				second_iv: empty()
				split:     false
				round:     policy.rounding
				stat:      status_for_div_zero_ray(entire(), ovf, policy)
				ovf:       ovf
				div_zero:  true
				valid:     true
			}
		}
		stat := status_for_div_zero_ray(iv1, ovf, policy)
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

	c0 := div_rounded(a.lo_val, b.lo_val)
	c1 := div_rounded(a.lo_val, b.hi_val)
	c2 := div_rounded(a.hi_val, b.lo_val)
	c3 := div_rounded(a.hi_val, b.hi_val)
	lo := min4_scalar(c0, c1, c2, c3)
	hi := max4_scalar(c0, c1, c2, c3)

	bnd := make_bound_from_scalar(lo, hi, a.is_bounded() && b.is_bounded(), false, policy)!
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
	lo := mul_rounded(lo_src, lo_src)
	hi := mul_rounded(hi_src, hi_src)
	return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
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
	lo := sqrt_rounded(a.lo_val)
	hi := sqrt_rounded(a.hi_val)
	return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
}

fn negate_scalar(r ScalarResult) ScalarResult {
	return ScalarResult{
		down:     norm_zero(-r.up)
		up:       norm_zero(-r.down)
		rn:       norm_zero(-r.rn)
		overflow: r.overflow
	}
}

fn pow_signed_rounded(x f64, n u64) ScalarResult {
	if x >= 0.0 {
		return pow_pos_rounded(x, n)
	}
	if (n & 1) == 0 {
		return pow_pos_rounded(-x, n)
	}
	return negate_scalar(pow_pos_rounded(-x, n))
}

fn pow_uint(a Interval, exp_mag u64, policy IntervalPolicy) !Bound {
	if a.is_empty() {
		return make_empty_bound(policy, false, false)
	}
	if exp_mag == 0 {
		one := ScalarResult{
			down: 1.0
			up:   1.0
			rn:   1.0
		}
		return make_bound_from_scalar(one, one, true, false, policy)
	}
	if exp_mag == 1 {
		lo := ScalarResult{
			down: a.lo_val
			up:   a.lo_val
			rn:   a.lo_val
		}
		hi := ScalarResult{
			down: a.hi_val
			up:   a.hi_val
			rn:   a.hi_val
		}
		return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
	}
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
		lo := pow_pos_rounded(lo_src, exp_mag)
		hi := pow_pos_rounded(hi_src, exp_mag)
		return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
	}
	lo := pow_signed_rounded(a.lo_val, exp_mag)
	hi := pow_signed_rounded(a.hi_val, exp_mag)
	return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
}

fn scalar_pos_inf() ScalarResult {
	return ScalarResult{
		down: math.inf(1)
		up:   math.inf(1)
		rn:   math.inf(1)
	}
}

fn scalar_neg_inf() ScalarResult {
	return ScalarResult{
		down: math.inf(-1)
		up:   math.inf(-1)
		rn:   math.inf(-1)
	}
}

fn pow_neg_uint(a Interval, exp_mag u64, policy IntervalPolicy) !Bound {
	if a.contains_zero() {
		if policy.div_zero_policy == .reject {
			return errors.new_literal(err_division_by_zero, .invalid_input, 'negative power of interval containing zero')
		}
		if a.lo_val == 0.0 && a.hi_val == 0.0 {
			return make_empty_bound(policy, false, true)
		}
		if (exp_mag & 1) == 0 {
			abs_lo := math.abs(a.lo_val)
			abs_hi := math.abs(a.hi_val)
			max_abs := if abs_lo > abs_hi { abs_lo } else { abs_hi }
			lo := pow_neg_pos_rounded(max_abs, exp_mag)
			return make_bound_from_scalar(lo, scalar_pos_inf(), false, true, policy)
		}
		if a.lo_val == 0.0 {
			lo := pow_neg_pos_rounded(a.hi_val, exp_mag)
			return make_bound_from_scalar(lo, scalar_pos_inf(), false, true, policy)
		}
		if a.hi_val == 0.0 {
			hi := negate_scalar(pow_neg_pos_rounded(-a.lo_val, exp_mag))
			return make_bound_from_scalar(scalar_neg_inf(), hi, false, true, policy)
		}
		// 0 strictly inside a with odd negative exponent: hull of (-Inf, -(-lo)^-m] U [hi^-m, +Inf),
		// applying the same inward ray-collapse rules as div_split.
		iv1, ovf1 := ray_lower_from_scalar(negate_scalar(pow_neg_pos_rounded(-a.lo_val, exp_mag)),
			policy)!
		iv2, ovf2 := ray_upper_from_scalar(pow_neg_pos_rounded(a.hi_val, exp_mag), policy)!
		ovf := ovf1 || ovf2
		if iv1.is_empty() && iv2.is_empty() {
			return make_empty_bound(policy, ovf, true)
		}
		if iv1.is_empty() {
			return Bound{
				val:      iv2
				round:    policy.rounding
				stat:     status_for_div_zero_ray(iv2, ovf, policy)
				ovf:      ovf
				div_zero: true
				valid:    true
			}
		}
		if iv2.is_empty() {
			return Bound{
				val:      iv1
				round:    policy.rounding
				stat:     status_for_div_zero_ray(iv1, ovf, policy)
				ovf:      ovf
				div_zero: true
				valid:    true
			}
		}
		stat := if policy.rounding == .outward {
			if ovf { EnclosureStatus.overflow_extended } else { EnclosureStatus.enclosed }
		} else {
			EnclosureStatus.non_enclosing
		}
		return Bound{
			val:      entire()
			round:    policy.rounding
			stat:     stat
			ovf:      ovf
			div_zero: true
			valid:    true
		}
	}
	if a.lo_val > 0.0 {
		lo := pow_neg_pos_rounded(a.hi_val, exp_mag)
		hi := pow_neg_pos_rounded(a.lo_val, exp_mag)
		return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
	}
	if (exp_mag & 1) == 0 {
		lo := pow_neg_pos_rounded(-a.lo_val, exp_mag)
		hi := pow_neg_pos_rounded(-a.hi_val, exp_mag)
		return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
	}
	lo := negate_scalar(pow_neg_pos_rounded(-a.hi_val, exp_mag))
	hi := negate_scalar(pow_neg_pos_rounded(-a.lo_val, exp_mag))
	return make_bound_from_scalar(lo, hi, a.is_bounded(), false, policy)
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
		one := ScalarResult{
			down: 1.0
			up:   1.0
			rn:   1.0
		}
		return make_bound_from_scalar(one, one, true, false, policy)
	}
	exp_mag := if n < 0 { u64(-(i64(n) + 1)) + u64(1) } else { u64(n) }
	if n < 0 {
		return pow_neg_uint(a, exp_mag, policy)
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
	z := ScalarResult{}
	mut acc := make_bound_from_scalar(z, z, true, false, policy)!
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
