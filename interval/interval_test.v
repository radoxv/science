module interval

import base.errors
import math

fn test_interval_policy_and_zero_values() {
	pol := IntervalPolicy{}
	if _ := pol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	zero_iv := Interval{}
	assert !zero_iv.is_valid()
	if _ := zero_iv.lo() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	e := empty()
	assert e.is_valid() && e.is_empty()
	if _ := e.lo() {
		assert false
	} else {
		assert errors.code_of(err) == err_empty_interval
		errors.destroy_error(err)
	}
	if _ := new(math.nan(), 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_bounds
		errors.destroy_error(err)
	}
	if _ := new(2.0, 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_bounds
		errors.destroy_error(err)
	}
}

fn test_rounding_primitives_bit_exact() {
	s_lo := add_down(0.1, 0.2)
	s_hi := add_up(0.1, 0.2)
	assert math.f64_bits(s_lo) == u64(0x3fd3333333333333)
	assert math.f64_bits(s_hi) == u64(0x3fd3333333333334)

	assert add_down(1.0, 2.0) == 3.0
	assert add_up(1.0, 2.0) == 3.0
	assert sub_down(5.0, 3.0) == 2.0
	assert sub_up(5.0, 3.0) == 2.0

	// Residual underflow product
	a_res := math.f64_from_bits(u64(0x0010000000000001))
	b_res := math.f64_from_bits(u64(0x3ff0000000000001))
	assert math.f64_bits(mul_down(a_res, b_res)) == u64(0x0010000000000002)
	assert math.f64_bits(mul_up(a_res, b_res)) == u64(0x0010000000000003)

	// Subnormal underflow to zero
	min_sub := math.f64_from_bits(u64(1))
	assert math.f64_bits(mul_down(min_sub, 0.5)) == u64(0)
	assert math.f64_bits(mul_up(min_sub, 0.5)) == u64(1)
	assert math.f64_bits(mul_down(-min_sub, 0.5)) == u64(0x8000000000000001)
	assert math.f64_bits(mul_up(-min_sub, 0.5)) == u64(0)

	// Sqrt(2)
	assert math.f64_bits(sqrt_down(2.0)) == u64(0x3ff6a09e667f3bcc)
	assert math.f64_bits(sqrt_up(2.0)) == u64(0x3ff6a09e667f3bcd)
	assert sqrt_down(4.0) == 2.0
	assert sqrt_up(4.0) == 2.0
	assert math.is_nan(sqrt_down(-1.0))

	// Div residual underflow
	assert math.is_nan(div_down(1.0, 0.0))
	assert div_down(1.0, 3.0) < div_up(1.0, 3.0)
	assert div_down(min_sub, 2.0) == 0.0
	assert div_up(min_sub, 2.0) == min_sub
}

fn test_interval_arithmetic_and_policies() ! {
	pol := strict_outward_policy()
	ext := extended_outward_policy()
	near := IntervalPolicy{
		rounding:        .nearest
		overflow_policy: .reject
		div_zero_policy: .reject
	}
	inw := IntervalPolicy{
		rounding:        .inward
		overflow_policy: .reject
		div_zero_policy: .reject
	}

	b_add := add(point(0.1)!, point(0.2)!, pol)!
	assert b_add.is_enclosure_guaranteed()
	assert b_add.status() == .enclosed

	b_near := add(point(0.1)!, point(0.2)!, near)!
	assert !b_near.is_enclosure_guaranteed()
	assert b_near.status() == .non_enclosing

	b_inw := add(point(0.1)!, point(0.2)!, inw)!
	assert !b_inw.is_enclosure_guaranteed()
	assert b_inw.interval().is_empty()
	assert b_inw.status() == .empty_domain

	// [0, 0] * entire() == [0, 0]
	b_ze := mul(point(0.0)!, entire(), ext)!
	assert b_ze.interval().equal(point(0.0)!)

	// Overflow reject vs saturate_inf
	big := math.f64_from_bits(u64(0x7fefffffffffffff))
	if _ := add(point(big)!, point(big)!, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	b_ovf := add(point(big)!, point(big)!, ext)!
	assert b_ovf.overflowed()
	assert b_ovf.status() == .overflow_extended
	assert math.is_inf(b_ovf.interval().hi()!, 1)

	// Already infinite input does NOT trigger finite overflow under .reject
	inf_iv := new_extended(1.0, math.inf(1))!
	b_inf := add(inf_iv, point(1.0)!, pol)!
	assert !b_inf.overflowed()
	assert math.is_inf(b_inf.interval().hi()!, 1)
}

fn test_div_split_square_sqrt_pow_dot_newton() ! {
	pol := strict_outward_policy()
	ext := extended_outward_policy()

	if _ := div(new(1.0, 2.0)!, new(-1.0, 1.0)!, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_division_by_zero
		errors.destroy_error(err)
	}

	sb := div_split(new(1.0, 2.0)!, new(-2.0, 4.0)!, ext)!
	assert sb.is_split()
	assert sb.first().hi()! == -0.5
	assert sb.second().lo()! == 0.25

	sb_zz := div_split(new(1.0, 2.0)!, point(0.0)!, ext)!
	assert !sb_zz.is_split()
	assert sb_zz.first().is_empty()
	assert sb_zz.status() == .empty_domain

	sq := square(new(-2.0, 3.0)!, pol)!
	assert sq.interval().equal(new(0.0, 9.0)!)

	if _ := sqrt(new(-1.0, 4.0)!, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}

	if _ := pow_int(point(0.0)!, 0, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := pow_int(new(-1.0, 1.0)!, -1, pol) {
		assert false
	} else {
		assert errors.code_of(err) == err_division_by_zero
		errors.destroy_error(err)
	}

	ns := newton_step(point(0.25)!, new(2.0, 4.0)!, new(1.0, 2.0)!, 1.5, pol)!
	assert ns.interval().lo()! == 1.375
	assert ns.interval().hi()! == 1.4375

	// Midpoint containment on subnormal point interval
	min_sub := math.f64_from_bits(u64(1))
	sub_iv := point(min_sub)!
	m := sub_iv.midpoint()!
	assert sub_iv.contains(m)
	assert math.f64_bits(m) == u64(1)
}

fn test_uncertainty_operations() ! {
	u1 := new_uncertainty_asymmetric(10.0, 1.0, 2.0, .worst_case_interval)!
	u2 := new_uncertainty_asymmetric(3.0, 4.0, 5.0, .worst_case_interval)!
	assert u1.is_enclosing()

	usub := u1.combine_sub(u2, .reject)!
	assert usub.nominal() == 7.0
	assert usub.lower_bound() == 6.0
	assert usub.upper_bound() == 6.0

	urss := new_uncertainty_symmetric(1.0, 0.5, .quadrature_rss)!
	assert !urss.is_enclosing()
	if _ := urss.to_interval(.reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_method_mismatch
		errors.destroy_error(err)
	}

	p_in := [urss]
	p_parts1 := [-1.0]
	p_parts2 := [-2.0, 3.0]
	u_in := [u1, u2]
	defer {
		unsafe {
			p_in.free()
			p_parts1.free()
			p_parts2.free()
			u_in.free()
		}
	}
	if _ := propagate_linear(1.0, p_parts1, p_in, .worst_case_interval, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_method_mismatch
		errors.destroy_error(err)
	}
	prop := propagate_linear(5.0, p_parts2, u_in, .linear_first_order, .reject)!
	assert prop.nominal() == 5.0
	assert prop.lower_bound() == 2.0 * 2.0 + 3.0 * 4.0
	assert prop.upper_bound() == 2.0 * 1.0 + 3.0 * 5.0

	// Worst-case interval addition enclosure of sub-ULP perturbation
	u_one := new_uncertainty_symmetric(1.0, 0.0, .worst_case_interval)!
	u_tiny := new_uncertainty_symmetric(math.ldexp(1.0, -54), 0.0, .worst_case_interval)!
	u_sum := u_one.combine_add(u_tiny, .reject)!
	u_sum_iv := u_sum.to_interval(.reject)!
	assert u_sum_iv.lo()! == 1.0
	assert u_sum_iv.hi()! == next_up(1.0)
	assert u_sum_iv.contains(1.0)

	// Worst-case interval overflow must fail closed even under .saturate_inf
	u_max := new_uncertainty_symmetric(0.0, math.f64_from_bits(u64(0x7fefffffffffffff)),
		.worst_case_interval)!
	u_two := new_uncertainty_symmetric(2.0, 0.0, .worst_case_interval)!
	if _ := u_max.combine_mul(u_two, .saturate_inf) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn test_fast_twosum_extreme_cancellation_and_pow_int_edge_cases() ! {
	max_f := math.f64_from_bits(u64(0x7fefffffffffffff))
	ulp_max := math.ldexp(1.0, 971)
	delta := 1.5 * ulp_max
	assert math.f64_bits(add_down(-delta, max_f)) == u64(0x7feffffffffffffd)
	assert math.f64_bits(add_down(max_f, -delta)) == u64(0x7feffffffffffffd)
	assert math.f64_bits(add_up(-delta, max_f)) == u64(0x7feffffffffffffe)
	assert math.f64_bits(add_up(max_f, -delta)) == u64(0x7feffffffffffffe)

	assert math.f64_bits(add_up(delta, -max_f)) == u64(0xffeffffffffffffd)
	assert math.f64_bits(add_up(-max_f, delta)) == u64(0xffeffffffffffffd)
	assert math.f64_bits(add_down(delta, -max_f)) == u64(0xffeffffffffffffe)
	assert math.f64_bits(add_down(-max_f, delta)) == u64(0xffeffffffffffffe)

	pol := strict_outward_policy()
	p_inv3 := pow_int(point(3.0)!, -1, pol)!
	assert p_inv3.status() == .enclosed

	p_min := pow_int(point(1.0)!, min_int, pol)!
	assert p_min.interval().lo()! == 1.0 && p_min.interval().hi()! == 1.0
	assert p_min.status() == .exact
}
