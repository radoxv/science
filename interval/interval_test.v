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

fn check_overflow_err(err IError) {
	assert errors.code_of(err) == err_overflow
	assert errors.code_of(err) != err_invalid_bounds
	errors.destroy_error(err)
}

fn test_per_endpoint_overflow_mixed_infinite_all_paths() ! {
	max_f := math.f64_from_bits(u64(0x7fefffffffffffff))
	pt_max := point(max_f)!
	pt_neg_max := point(-max_f)!
	pt_one := point(1.0)!
	pt_two := point(2.0)!
	pt_half := point(0.5)!

	neg_inf_to_max := new_extended(math.inf(-1), max_f)!
	max_to_pos_inf := new_extended(max_f, math.inf(1))!
	neg_inf_to_neg_max := new_extended(math.inf(-1), -max_f)!
	big_pos_inf := new_extended(1e200, math.inf(1))!
	neg_inf_big_neg := new_extended(math.inf(-1), -1e200)!
	neg_inf_big_pos := new_extended(math.inf(-1), 1e200)!

	roundings := [RoundingMode.outward, .nearest, .inward]
	defer {
		unsafe { roundings.free() }
	}
	for r in roundings {
		rej := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .reject
		}
		rej_ext_div := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .extended
		}
		sat := IntervalPolicy{
			rounding:        r
			overflow_policy: .saturate_inf
			div_zero_policy: .reject
		}
		sat_ext_div := IntervalPolicy{
			rounding:        r
			overflow_policy: .saturate_inf
			div_zero_policy: .extended
		}

		// 1. add: [-Inf, M] + [M, M], [M, +Inf] + [M, M], [-Inf, -M] + [-M, -M], [M, +Inf] + [1, 1]
		if _ := add(neg_inf_to_max, pt_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := add(max_to_pos_inf, pt_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := add(neg_inf_to_neg_max, pt_neg_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := add(max_to_pos_inf, pt_one, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}

		b_hi := add(neg_inf_to_max, pt_max, sat)!
		assert b_hi.overflowed()
		if r == .outward {
			assert b_hi.status() == .overflow_extended && b_hi.is_enclosure_guaranteed()
			assert math.is_inf(b_hi.interval().lo()!, -1) && math.is_inf(b_hi.interval().hi()!, 1)
		} else if r == .nearest {
			assert b_hi.status() == .non_enclosing
			assert math.is_inf(b_hi.interval().lo()!, -1) && math.is_inf(b_hi.interval().hi()!, 1)
		} else {
			assert b_hi.status() == .non_enclosing
			assert math.is_inf(b_hi.interval().lo()!, -1) && b_hi.interval().hi()! == max_f
		}

		b_lo := add(max_to_pos_inf, pt_max, sat)!
		assert b_lo.overflowed()
		if r == .outward {
			assert b_lo.status() == .overflow_extended && b_lo.is_enclosure_guaranteed()
			assert b_lo.interval().lo()! == max_f && math.is_inf(b_lo.interval().hi()!, 1)
		} else if r == .nearest {
			assert b_lo.status() == .non_enclosing
			assert b_lo.interval().lo()! == max_f && math.is_inf(b_lo.interval().hi()!, 1)
		} else {
			assert b_lo.interval().is_empty() && b_lo.status() == .empty_domain
		}

		b_neg := add(neg_inf_to_neg_max, pt_neg_max, sat)!
		assert b_neg.overflowed()
		if r == .inward {
			assert b_neg.interval().is_empty() && b_neg.status() == .empty_domain
		} else {
			assert math.is_inf(b_neg.interval().lo()!, -1) && b_neg.interval().hi()! == -max_f
		}

		// 2. sub: [M, +Inf] - [-M, -M], [-Inf, M] - [-M, -M], [-Inf, -M] - [M, M]
		if _ := sub(max_to_pos_inf, pt_neg_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := sub(neg_inf_to_max, pt_neg_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := sub(neg_inf_to_neg_max, pt_max, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		sub_sat := sub(max_to_pos_inf, pt_neg_max, sat)!
		assert sub_sat.overflowed()
		if r == .inward {
			assert sub_sat.interval().is_empty()
		} else {
			assert sub_sat.interval().lo()! == max_f && math.is_inf(sub_sat.interval().hi()!, 1)
		}

		// 3. mul: [M, +Inf] * [2, 2], [-Inf, M] * [2, 2], [-2, +Inf] * [1, M]
		if _ := mul(max_to_pos_inf, pt_two, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := mul(neg_inf_to_max, pt_two, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := mul(new_extended(-2.0, math.inf(1))!, new(1.0, max_f)!, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		mul_sat := mul(max_to_pos_inf, pt_two, sat)!
		assert mul_sat.overflowed()
		if r == .inward {
			assert mul_sat.interval().is_empty()
		} else {
			assert mul_sat.interval().lo()! == max_f && math.is_inf(mul_sat.interval().hi()!, 1)
		}

		// 4. div_split WITHOUT zero: [M, +Inf] / [0.5, 0.5], [-Inf, M] / [0.5, 0.5]
		if _ := div_split(max_to_pos_inf, pt_half, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(neg_inf_to_max, pt_half, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		dno_sat := div_split(max_to_pos_inf, pt_half, sat)!
		assert !dno_sat.is_split()
		if r == .inward {
			assert dno_sat.first().is_empty() && dno_sat.status() == .empty_domain
		} else {
			assert dno_sat.first().lo()! == max_f && math.is_inf(dno_sat.first().hi()!, 1)
		}

		// 5. div_split WITH zero (endpoint and interior zero)
		if _ := div_split(max_to_pos_inf, new(0.0, 0.5)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(neg_inf_to_neg_max, new(0.0, 0.5)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(max_to_pos_inf, new(-0.5, 0.0)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(neg_inf_to_neg_max, new(-0.5, 0.0)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(max_to_pos_inf, new(-0.5, 0.5)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := div_split(neg_inf_to_neg_max, new(-0.5, 0.5)!, rej_ext_div) {
			assert false
		} else {
			check_overflow_err(err)
		}

		dz_ep := div_split(max_to_pos_inf, new(0.0, 0.5)!, sat_ext_div)!
		if r == .inward {
			assert dz_ep.first().is_empty() && dz_ep.status() == .empty_domain
		} else {
			assert dz_ep.first().lo()! == max_f && math.is_inf(dz_ep.first().hi()!, 1)
		}
		dz_int := div_split(max_to_pos_inf, new(-0.5, 0.5)!, sat_ext_div)!
		if r == .inward {
			assert !dz_int.is_split() && dz_int.first().is_empty()
				&& dz_int.status() == .empty_domain
		} else {
			assert dz_int.is_split()
			assert math.is_inf(dz_int.first().lo()!, -1) && dz_int.first().hi()! == -max_f
			assert dz_int.second().lo()! == max_f && math.is_inf(dz_int.second().hi()!, 1)
		}
		// Asymmetric interior zero: only left ray overflows
		dz_asym := div_split(max_to_pos_inf, new(-0.5, 2.0)!, sat_ext_div)!
		if r == .inward {
			assert !dz_asym.is_split() && !dz_asym.first().is_empty()
			assert dz_asym.first().lo()! > 0.0 && math.is_inf(dz_asym.first().hi()!, 1)
		} else {
			assert dz_asym.is_split()
		}

		// 6. square: [1e200, +Inf]^2 and [-Inf, -1e200]^2
		if _ := square(big_pos_inf, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := square(neg_inf_big_neg, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		sq_sat := square(big_pos_inf, sat)!
		assert sq_sat.overflowed()
		if r == .inward {
			assert sq_sat.interval().is_empty() && sq_sat.status() == .empty_domain
		} else {
			assert sq_sat.interval().lo()! == max_f && math.is_inf(sq_sat.interval().hi()!, 1)
		}

		// 7. pow_uint (via pow_int): even and odd powers on semi-infinite intervals
		if _ := pow_int(big_pos_inf, 2, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := pow_int(big_pos_inf, 3, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := pow_int(big_pos_inf, 4, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := pow_int(neg_inf_big_neg, 2, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := pow_int(neg_inf_big_neg, 3, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		if _ := pow_int(neg_inf_big_pos, 3, rej) {
			assert false
		} else {
			check_overflow_err(err)
		}
		p3_sat := pow_int(neg_inf_big_neg, 3, sat)!
		assert p3_sat.overflowed()
		if r == .inward {
			assert p3_sat.interval().is_empty() && p3_sat.status() == .empty_domain
		} else {
			assert math.is_inf(p3_sat.interval().lo()!, -1) && p3_sat.interval().hi()! == -max_f
		}
	}

	// Negative controls: genuinely infinite endpoints (not finite overflow) stay valid under .reject
	// across all three rounding modes.
	for r in roundings {
		pol_r := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .reject
		}
		rej_ext_r := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .extended
		}
		b_mul_inf := mul(new_extended(math.inf(-1), 2.0)!, new(-max_f, 2.0)!, pol_r)!
		assert !b_mul_inf.overflowed() && b_mul_inf.interval().equal(entire())
		b_div_inf := div_split(new_extended(1.0, math.inf(1))!, new_extended(1.0, math.inf(1))!,
			pol_r)!
		assert !b_div_inf.ovf && b_div_inf.first().lo()! == 0.0
			&& math.is_inf(b_div_inf.first().hi()!, 1)
		b_div_zero_ok := div_split(new_extended(1.0, math.inf(1))!, new(0.0, 0.5)!, rej_ext_r)!
		assert !b_div_zero_ok.ovf && b_div_zero_ok.first().lo()! == 2.0
			&& math.is_inf(b_div_zero_ok.first().hi()!, 1)
		b_sq_zero_inf := square(new_extended(-1e200, math.inf(1))!, pol_r)!
		assert !b_sq_zero_inf.overflowed() && b_sq_zero_inf.interval().lo()! == 0.0
			&& math.is_inf(b_sq_zero_inf.interval().hi()!, 1)
		b_pow_inf := pow_int(new_extended(1.0, math.inf(1))!, 3, pol_r)!
		assert !b_pow_inf.overflowed() && b_pow_inf.interval().lo()! == 1.0
			&& math.is_inf(b_pow_inf.interval().hi()!, 1)
	}

	// from_mid_rad overflow across rounding modes
	for r in roundings {
		rej_r := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .reject
		}
		sat_r := IntervalPolicy{
			rounding:        r
			overflow_policy: .saturate_inf
			div_zero_policy: .reject
		}
		if _ := from_mid_rad(max_f, 1.0, rej_r) {
			assert false
		} else {
			check_overflow_err(err)
		}
		mr_sat := from_mid_rad(max_f, 1.0, sat_r)!
		assert mr_sat.overflowed()
	}

	// div() hull when split overflows under .saturate_inf
	for r in roundings {
		sat_ext := IntervalPolicy{
			rounding:        r
			overflow_policy: .saturate_inf
			div_zero_policy: .extended
		}
		d_hull := div(max_to_pos_inf, new(-0.5, 0.5)!, sat_ext)!
		assert d_hull.overflowed() && d_hull.division_by_zero()
		if r == .outward {
			assert d_hull.interval().equal(entire())
			assert d_hull.status() == .overflow_extended && d_hull.is_enclosure_guaranteed()
		} else if r == .nearest {
			assert d_hull.interval().equal(entire()) && d_hull.status() == .non_enclosing
		} else {
			assert d_hull.interval().is_empty() && d_hull.status() == .empty_domain
		}
	}

	// div_split touching/overlapping rays merge into unsplit entire() (preserves disjointness)
	ext := extended_outward_policy()
	sb_ent := div_split(point(1.0)!, entire(), ext)!
	assert !sb_ent.is_split() && sb_ent.first().equal(entire()) && sb_ent.second().is_empty()
	min_sub := math.f64_from_bits(u64(1))
	sb_sub := div_split(point(min_sub)!, new(-2.0, 2.0)!, ext)!
	assert !sb_sub.is_split() && sb_sub.first().equal(entire()) && sb_sub.second().is_empty()

	// High-precision pow_int near max_f64 (must NOT falsely overflow)
	pol := strict_outward_policy()
	near_sat := IntervalPolicy{
		rounding:        .nearest
		overflow_policy: .saturate_inf
		div_zero_policy: .reject
	}
	x6 := math.f64_from_bits(u64(0x4a9965fea53d6e3c))
	p6 := pow_int(point(x6)!, 6, pol)!
	assert !p6.overflowed() && p6.is_enclosure_guaranteed()
	p6_rn := pow_int(point(x6)!, 6, near_sat)!
	assert !p6_rn.overflowed() && math.f64_bits(p6_rn.interval().lo()!) == u64(0x7feffffffffffffc)

	x22 := math.f64_from_bits(u64(0x42d75a07cfb107ed))
	p22 := pow_int(new_extended(x22, math.inf(1))!, 22, pol)!
	assert !p22.overflowed() && p22.is_enclosure_guaranteed()
	p22_rn := pow_int(point(x22)!, 22, near_sat)!
	assert !p22_rn.overflowed() && math.f64_bits(p22_rn.interval().lo()!) == u64(0x7feffffffffffffa)

	// Negative powers: inward empty propagation, overflow detection, no false intermediate overflow, [0,0]^-k empty_domain
	inw_rej := IntervalPolicy{
		rounding:        .inward
		overflow_policy: .reject
		div_zero_policy: .reject
	}
	p3_inw := pow_int(point(3.0)!, -1, inw_rej)!
	assert p3_inw.interval().is_empty() && p3_inw.status() == .empty_domain

	if _ := pow_int(point(1e-200)!, -2, inw_rej) {
		assert false
	} else {
		check_overflow_err(err)
	}

	rej_ext := IntervalPolicy{
		rounding:        .outward
		overflow_policy: .reject
		div_zero_policy: .extended
	}
	big_pow2 := math.ldexp(1.0, 520)
	p_rec := pow_int(new(0.0, big_pow2)!, -2, rej_ext)!
	assert !p_rec.overflowed() && p_rec.division_by_zero()
	assert p_rec.interval().lo()! == math.ldexp(1.0, -1040)
	assert math.is_inf(p_rec.interval().hi()!, 1)

	p_odd_inf := pow_int(new_extended(-math.ldexp(1.0, 400), math.inf(1))!, -3, rej_ext)!
	assert !p_odd_inf.overflowed() && p_odd_inf.division_by_zero()
		&& p_odd_inf.interval().equal(entire())

	p_zero_neg := pow_int(point(0.0)!, -2, ext)!
	assert p_zero_neg.interval().is_empty() && p_zero_neg.status() == .empty_domain
		&& p_zero_neg.division_by_zero()

	// Extreme exponent error-amplification soundness (-2^31 = -2147483648): outward enclosure must
	// strictly enclose exact values even after 31 squarings.
	xe1 := math.f64_from_bits(u64(0x3fefffffe1c5e83c))
	pe1 := pow_int(point(xe1)!, -2147483648, pol)!
	assert pe1.is_enclosure_guaranteed()
	assert math.f64_bits(pe1.interval().hi()!) >= u64(0x4ad5998b5940c07e)

	xe2 := math.f64_from_bits(u64(0x3fefffffe07394a2))
	pe2 := pow_int(point(xe2)!, -2147483648, pol)!
	assert pe2.is_enclosure_guaranteed()
	assert math.f64_bits(pe2.interval().hi()!) >= u64(0x4b50ac9423734265)

	// Subnormal single-rounded .nearest powers (no double rounding)
	xs1 := math.f64_from_bits(u64(0x1ffc8eff35ca734f))
	ps1 := pow_int(point(xs1)!, 2, near_sat)!
	sq1 := square(point(xs1)!, near_sat)!
	assert math.f64_bits(ps1.interval().lo()!) == u64(0x000cbe5ecf898817)
	assert ps1.interval().equal(sq1.interval())

	xs2 := math.f64_from_bits(u64(0x7fe25f45a930a3ca))
	ps2 := pow_int(point(xs2)!, -1, near_sat)!
	assert math.f64_bits(ps2.interval().lo()!) == u64(0x0006f7918963feb1)

	// Odd negative power crossing zero under .inward + .saturate_inf collapses empty rays
	inw_sat_ext := IntervalPolicy{
		rounding:        .inward
		overflow_policy: .saturate_inf
		div_zero_policy: .extended
	}
	p_sub_inw := pow_int(new(-min_sub, min_sub)!, -1, inw_sat_ext)!
	assert p_sub_inw.interval().is_empty() && p_sub_inw.status() == .empty_domain
		&& p_sub_inw.overflowed() && p_sub_inw.division_by_zero()
	// Asymmetric inward ray collapse: only left ray overflows
	p_asym_inw := pow_int(new(-min_sub, 2.0)!, -1, inw_sat_ext)!
	assert !p_asym_inw.interval().is_empty() && p_asym_inw.interval().lo()! == 0.5
		&& math.is_inf(p_asym_inw.interval().hi()!, 1) && p_asym_inw.overflowed()

	// Exact n = -1 reciprocal preserves nonempty inward intervals without extra DD widening.
	p_tight_inw := pow_int(new(1.0 - math.ldexp(1.0, -52), 1.0 - math.ldexp(1.0, -53))!,
		-1, inw_rej)!
	assert !p_tight_inw.interval().is_empty()
	assert p_tight_inw.interval().lo()! == 1.0 + math.ldexp(1.0, -52)
	assert p_tight_inw.interval().hi()! == 1.0 + math.ldexp(1.0, -52)
}
