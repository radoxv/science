module interval

import base.errors
import math

struct LawRng {
mut:
	state u64
}

fn (mut r LawRng) next_u64() u64 {
	mut x := r.state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	r.state = x
	return x
}

fn (mut r LawRng) next_f64() f64 {
	return f64(r.next_u64() >> 11) / f64(u64(1) << 53)
}

fn test_interval_error_code_range() {
	assert err_invalid_policy >= 231500 && err_length_mismatch <= 231999
}

fn test_inclusion_isotonicity_pinned_seed() ! {
	mut rng := LawRng{
		state: u64(0x51a30001)
	}
	pol := strict_outward_policy()
	for _ in 0 .. 120 {
		a1 := (rng.next_f64() - 0.5) * 40.0
		a2 := a1 + rng.next_f64() * 10.0
		b1 := (rng.next_f64() - 0.5) * 40.0
		b2 := b1 + rng.next_f64() * 10.0

		a_sub := new(a1, a2)!
		a_sup := new(a1 - rng.next_f64() * 2.0, a2 + rng.next_f64() * 2.0)!
		b_sub := new(b1, b2)!
		b_sup := new(b1 - rng.next_f64() * 2.0, b2 + rng.next_f64() * 2.0)!

		assert add(a_sub, b_sub, pol)!.interval().subset_of(add(a_sup, b_sup, pol)!.interval())
		assert sub(a_sub, b_sub, pol)!.interval().subset_of(sub(a_sup, b_sup, pol)!.interval())
		assert mul(a_sub, b_sub, pol)!.interval().subset_of(mul(a_sup, b_sup, pol)!.interval())
		assert square(a_sub, pol)!.interval().subset_of(square(a_sup, pol)!.interval())
		if !b_sup.contains_zero() {
			assert div(a_sub, b_sub, pol)!.interval().subset_of(div(a_sup, b_sup, pol)!.interval())
		}
		if a_sup.lo()! >= 0.0 {
			assert sqrt(a_sub, pol)!.interval().subset_of(sqrt(a_sup, pol)!.interval())
		}

		// Point sampling oracle: f(x, y) must be contained in [lo, hi]
		xa := a_sub.midpoint()!
		yb := b_sub.midpoint()!
		assert add(a_sub, b_sub, pol)!.interval().contains(xa + yb)
		assert sub(a_sub, b_sub, pol)!.interval().contains(xa - yb)
		assert mul(a_sub, b_sub, pol)!.interval().contains(xa * yb)
		assert square(a_sub, pol)!.interval().contains(xa * xa)
		if !b_sub.contains_zero() {
			assert div(a_sub, b_sub, pol)!.interval().contains(xa / yb)
		}
	}
}

fn test_algebraic_identities_and_empty_propagation() ! {
	pol := strict_outward_policy()
	a := new(-3.5, 2.25)!
	b := new(1.25, 4.5)!
	e := empty()

	assert neg(neg(a)!)!.equal(a)
	assert add(a, b, pol)!.interval().equal(add(b, a, pol)!.interval())
	assert mul(a, b, pol)!.interval().equal(mul(b, a, pol)!.interval())
	assert square(a, pol)!.interval().subset_of(mul(a, a, pol)!.interval())
	assert intersect(a, b)!.subset_of(a)
	assert a.subset_of(hull(a, b)!)

	assert add(a, e, pol)!.interval().is_empty()
	assert mul(e, b, pol)!.interval().is_empty()
	assert square(e, pol)!.interval().is_empty()
	assert sqrt(e, pol)!.interval().is_empty()
	assert math.is_finite(a.midpoint()!) && a.contains(a.midpoint()!)
}

fn exact_add_sign_ok(a f64, b f64, lo f64, hi f64) bool {
	mut x := a
	mut y := b
	if math.abs(y) > math.abs(x) {
		x = b
		y = a
	}
	s := x + y
	if math.is_inf(s, 0) {
		return lo <= s && s <= hi
	}
	e := y - (s - x)
	lo_ok := if lo == s { e >= 0.0 } else { lo < s }
	hi_ok := if hi == s { e <= 0.0 } else { s < hi }
	return lo_ok && hi_ok
}

fn exact_mul_sign_ok(a f64, b f64, lo f64, hi f64) bool {
	p := a * b
	if p == 0.0 {
		return lo <= 0.0 && 0.0 <= hi
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	pm := ma * mb
	em := math.fma(ma, mb, -pm)
	ps := math.ldexp(p, -(ea + eb))
	res := (pm - ps) + em
	lo_ok := if lo == p { res >= 0.0 } else { lo < p }
	hi_ok := if hi == p { res <= 0.0 } else { p < hi }
	return lo_ok && hi_ok
}

fn exact_div_sign_ok(a f64, b f64, lo f64, hi f64) bool {
	q := a / b
	if q == 0.0 {
		return lo <= 0.0 && 0.0 <= hi
	}
	ma, ea := math.frexp(a)
	mq, eq := math.frexp(q)
	mb, eb := math.frexp(b)
	pm := mq * mb
	em := math.fma(mq, mb, -pm)
	as_val := math.ldexp(ma, ea - eq - eb)
	r := (as_val - pm) - em
	// exact a/b - q = r / b
	signed_r := if b > 0.0 { r } else { -r }
	lo_ok := if lo == q { signed_r >= 0.0 } else { lo < q }
	hi_ok := if hi == q { signed_r <= 0.0 } else { q < hi }
	return lo_ok && hi_ok
}

fn test_exact_error_oracle_adversarial_bits() ! {
	pol := strict_outward_policy()
	max_f := math.f64_from_bits(u64(0x7fefffffffffffff))
	ulp_max := math.ldexp(1.0, 971)
	min_sub := math.f64_from_bits(u64(1))
	min_norm_plus := math.f64_from_bits(u64(0x0010000000000001))
	one_plus := math.f64_from_bits(u64(0x3ff0000000000001))

	add_pairs := [
		[0.1, 0.2],
		[max_f, -1.5 * ulp_max],
		[-1.5 * ulp_max, max_f],
		[-max_f, 1.5 * ulp_max],
		[min_sub, min_sub],
		[min_sub, -0.5 * min_sub],
		[1.0, math.ldexp(1.0, -54)],
	]
	defer {
		unsafe {
			for p in add_pairs {
				p.free()
			}
			add_pairs.free()
		}
	}
	for p in add_pairs {
		b := add(point(p[0])!, point(p[1])!, pol)!
		lo := b.interval().lo()!
		hi := b.interval().hi()!
		assert exact_add_sign_ok(p[0], p[1], lo, hi)
		assert hi <= next_up(lo)
	}

	mul_pairs := [
		[0.1, 0.2],
		[min_norm_plus, one_plus],
		[min_sub, 0.5],
		[1.0 + math.ldexp(1.0, -52), 1.0 - math.ldexp(1.0, -52)],
	]
	defer {
		unsafe {
			for p in mul_pairs {
				p.free()
			}
			mul_pairs.free()
		}
	}
	for p in mul_pairs {
		b := mul(point(p[0])!, point(p[1])!, pol)!
		lo := b.interval().lo()!
		hi := b.interval().hi()!
		assert exact_mul_sign_ok(p[0], p[1], lo, hi)
		assert hi <= next_up(lo)
	}

	div_pairs := [
		[1.0, 3.0],
		[-1.0, 3.0],
		[min_sub, 3.0],
		[min_norm_plus, one_plus],
	]
	defer {
		unsafe {
			for p in div_pairs {
				p.free()
			}
			div_pairs.free()
		}
	}
	for p in div_pairs {
		b := div(point(p[0])!, point(p[1])!, pol)!
		lo := b.interval().lo()!
		hi := b.interval().hi()!
		assert exact_div_sign_ok(p[0], p[1], lo, hi)
		assert hi <= next_up(lo)
	}
}

fn test_law_mixed_infinite_overflow_never_returns_invalid_bounds() ! {
	max_f := math.f64_from_bits(u64(0x7fefffffffffffff))
	pt_max := point(max_f)!
	pt_neg_max := point(-max_f)!
	pt_two := point(2.0)!
	pt_half := point(0.5)!
	cases_a := [
		new_extended(max_f, math.inf(1))!,
		new_extended(math.inf(-1), max_f)!,
		new_extended(math.inf(-1), -max_f)!,
	]
	defer {
		unsafe { cases_a.free() }
	}
	roundings := [RoundingMode.outward, .nearest, .inward]
	defer {
		unsafe { roundings.free() }
	}
	for r in roundings {
		rej := IntervalPolicy{
			rounding:        r
			overflow_policy: .reject
			div_zero_policy: .extended
		}
		sat := IntervalPolicy{
			rounding:        r
			overflow_policy: .saturate_inf
			div_zero_policy: .extended
		}
		for iv in cases_a {
			// Every saturating overflow must produce a valid Bound/SplitBound (never err_invalid_bounds)
			// and under .outward must guarantee enclosure with .overflow_extended.
			hi_iv := iv.hi()!
			b_add := if hi_iv == -max_f {
				add(iv, pt_neg_max, sat)!
			} else {
				add(iv, pt_max, sat)!
			}
			assert b_add.is_valid() && b_add.overflowed()
			if r == .outward {
				assert b_add.is_enclosure_guaranteed() && b_add.status() == .overflow_extended
			}

			b_sub := if hi_iv == -max_f {
				sub(iv, pt_max, sat)!
			} else {
				sub(iv, pt_neg_max, sat)!
			}
			assert b_sub.is_valid() && b_sub.overflowed()

			b_mul := mul(iv, pt_two, sat)!
			assert b_mul.is_valid() && b_mul.overflowed()

			b_div := div(iv, pt_half, sat)!
			assert b_div.is_valid() && b_div.overflowed()

			b_pow := pow_int(iv, 3, sat)!
			assert b_pow.is_valid() && b_pow.overflowed()

			// Under .reject, every one of these must fail with err_overflow (231506).
			if _ := mul(iv, pt_two, rej) {
				assert false
			} else {
				assert errors.code_of(err) == err_overflow
				errors.destroy_error(err)
			}
			if _ := div_split(iv, pt_half, rej) {
				assert false
			} else {
				assert errors.code_of(err) == err_overflow
				errors.destroy_error(err)
			}
			if _ := pow_int(iv, 3, rej) {
				assert false
			} else {
				assert errors.code_of(err) == err_overflow
				errors.destroy_error(err)
			}
		}
	}
}
