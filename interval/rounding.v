module interval

import math

const max_f64_bits = u64(0x7fefffffffffffff)
const min_subnormal_bits = u64(1)
const sign_mask = u64(0x8000000000000000)
const res_underflow_thresh = math.f64_from_bits(u64(0x0360000000000000)) // 2^-969
const res_div_thresh = math.f64_from_bits(u64(0x0370000000000000)) // 2^-968

// next_down returns the greatest IEEE-754 f64 strictly less than x
// (`-Inf -> -Inf`, `+Inf -> max_f64`, `NaN -> NaN`, `+/-0.0 -> -min_subnormal`).
// Built under `-ffp-contract=off` assuming IEEE-754 round-to-nearest-even CPU mode.
pub fn next_down(x f64) f64 {
	res := -next_up(-x)
	return if res == 0.0 { 0.0 } else { res }
}

// next_up returns the least IEEE-754 f64 strictly greater than x
// (`+Inf -> +Inf`, `-Inf -> -max_f64`, `NaN -> NaN`, `+/-0.0 -> +min_subnormal`).
pub fn next_up(x f64) f64 {
	if math.is_nan(x) || math.is_inf(x, 1) {
		return x
	}
	if math.is_inf(x, -1) {
		return -math.f64_from_bits(max_f64_bits)
	}
	if x == 0.0 {
		return math.f64_from_bits(min_subnormal_bits)
	}
	bits := math.f64_bits(x)
	if x > 0.0 {
		return math.f64_from_bits(bits + 1)
	}
	next_bits := bits - 1
	if next_bits == sign_mask {
		return 0.0
	}
	return math.f64_from_bits(next_bits)
}

struct ScalarResult {
	down     f64
	up       f64
	rn       f64
	overflow bool
}

fn scalar_norm_zero(x f64) f64 {
	return if x == 0.0 { 0.0 } else { x }
}

fn add_rounded(a f64, b f64) ScalarResult {
	if math.is_nan(a) || math.is_nan(b) {
		n := math.nan()
		return ScalarResult{
			down: n
			up:   n
			rn:   n
		}
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if (math.is_inf(a, 1) && math.is_inf(b, -1))
			|| (math.is_inf(a, -1) && math.is_inf(b, 1)) {
			n := math.nan()
			return ScalarResult{
				down: n
				up:   n
				rn:   n
			}
		}
		inf_val := if math.is_inf(a, 1) || math.is_inf(b, 1) { math.inf(1) } else { math.inf(-1) }
		return ScalarResult{
			down: inf_val
			up:   inf_val
			rn:   inf_val
		}
	}
	mut x := a
	mut y := b
	if math.abs(y) > math.abs(x) {
		x = b
		y = a
	}
	s := x + y
	if math.is_inf(s, 1) {
		return ScalarResult{
			down:     math.f64_from_bits(max_f64_bits)
			up:       math.inf(1)
			rn:       math.inf(1)
			overflow: true
		}
	}
	if math.is_inf(s, -1) {
		return ScalarResult{
			down:     math.inf(-1)
			up:       -math.f64_from_bits(max_f64_bits)
			rn:       math.inf(-1)
			overflow: true
		}
	}
	z := s - x
	e := y - z
	s_norm := scalar_norm_zero(s)
	down := if e < 0.0 { next_down(s) } else { s_norm }
	up := if e > 0.0 { next_up(s) } else { s_norm }
	return ScalarResult{
		down:     down
		up:       up
		rn:       s_norm
		overflow: !math.is_finite(down) || !math.is_finite(up)
	}
}

fn sub_rounded(a f64, b f64) ScalarResult {
	return add_rounded(a, -b)
}

// add_down computes `a + b` rounded toward `-Inf` via magnitude-ordered FastTwoSum EFT.
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_down(a f64, b f64) f64 {
	return add_rounded(a, b).down
}

// add_up computes `a + b` rounded toward `+Inf` via magnitude-ordered FastTwoSum EFT.
// Returns `-max_f64` on negative finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_up(a f64, b f64) f64 {
	return add_rounded(a, b).up
}

// sub_down computes `a - b` rounded toward `-Inf` via Knuth TwoSum EFT.
pub fn sub_down(a f64, b f64) f64 {
	return add_down(a, -b)
}

// sub_up computes `a - b` rounded toward `+Inf` via Knuth TwoSum EFT.
pub fn sub_up(a f64, b f64) f64 {
	return add_up(a, -b)
}

fn mul_residual_sign(a f64, b f64, p f64) f64 {
	if math.abs(p) >= res_underflow_thresh {
		return math.fma(a, b, -p)
	}
	ma, ea := math.frexp(a)
	mb, eb := math.frexp(b)
	pm := ma * mb
	em := math.fma(ma, mb, -pm)
	ps := math.ldexp(p, -(ea + eb))
	return (pm - ps) + em
}

fn mul_rounded(a f64, b f64) ScalarResult {
	if math.is_nan(a) || math.is_nan(b) {
		n := math.nan()
		return ScalarResult{
			down: n
			up:   n
			rn:   n
		}
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if a == 0.0 || b == 0.0 {
			n := math.nan()
			return ScalarResult{
				down: n
				up:   n
				rn:   n
			}
		}
		inf_val := if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
		return ScalarResult{
			down: inf_val
			up:   inf_val
			rn:   inf_val
		}
	}
	if a == 0.0 || b == 0.0 {
		return ScalarResult{}
	}
	p := a * b
	if math.is_inf(p, 1) {
		return ScalarResult{
			down:     math.f64_from_bits(max_f64_bits)
			up:       math.inf(1)
			rn:       math.inf(1)
			overflow: true
		}
	}
	if math.is_inf(p, -1) {
		return ScalarResult{
			down:     math.inf(-1)
			up:       -math.f64_from_bits(max_f64_bits)
			rn:       math.inf(-1)
			overflow: true
		}
	}
	if p == 0.0 {
		if (a < 0.0) != (b < 0.0) {
			return ScalarResult{
				down: -math.f64_from_bits(min_subnormal_bits)
				up:   0.0
				rn:   0.0
			}
		}
		return ScalarResult{
			down: 0.0
			up:   math.f64_from_bits(min_subnormal_bits)
			rn:   0.0
		}
	}
	r := mul_residual_sign(a, b, p)
	down := if r < 0.0 { next_down(p) } else { p }
	up := if r > 0.0 { next_up(p) } else { p }
	return ScalarResult{
		down:     down
		up:       up
		rn:       scalar_norm_zero(p)
		overflow: !math.is_finite(down) || !math.is_finite(up)
	}
}

// mul_down computes `a * b` rounded toward `-Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `0 * Inf`.
pub fn mul_down(a f64, b f64) f64 {
	return mul_rounded(a, b).down
}

// mul_up computes `a * b` rounded toward `+Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
pub fn mul_up(a f64, b f64) f64 {
	return mul_rounded(a, b).up
}

fn div_residual_sign(a f64, b f64, q f64) f64 {
	if math.abs(a) >= res_div_thresh {
		return math.fma(-q, b, a)
	}
	ma, ea := math.frexp(a)
	mq, eq := math.frexp(q)
	mb, eb := math.frexp(b)
	pm := mq * mb
	em := math.fma(mq, mb, -pm)
	as_val := math.ldexp(ma, ea - eq - eb)
	return (as_val - pm) - em
}

fn div_rounded(a f64, b f64) ScalarResult {
	if math.is_nan(a) || math.is_nan(b) || b == 0.0 {
		n := math.nan()
		return ScalarResult{
			down: n
			up:   n
			rn:   n
		}
	}
	if math.is_inf(a, 0) && math.is_inf(b, 0) {
		n := math.nan()
		return ScalarResult{
			down: n
			up:   n
			rn:   n
		}
	}
	if math.is_inf(a, 0) {
		inf_val := if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
		return ScalarResult{
			down: inf_val
			up:   inf_val
			rn:   inf_val
		}
	}
	if math.is_inf(b, 0) || a == 0.0 {
		return ScalarResult{}
	}
	q := a / b
	if math.is_inf(q, 1) {
		return ScalarResult{
			down:     math.f64_from_bits(max_f64_bits)
			up:       math.inf(1)
			rn:       math.inf(1)
			overflow: true
		}
	}
	if math.is_inf(q, -1) {
		return ScalarResult{
			down:     math.inf(-1)
			up:       -math.f64_from_bits(max_f64_bits)
			rn:       math.inf(-1)
			overflow: true
		}
	}
	if q == 0.0 {
		if (a < 0.0) != (b < 0.0) {
			return ScalarResult{
				down: -math.f64_from_bits(min_subnormal_bits)
				up:   0.0
				rn:   0.0
			}
		}
		return ScalarResult{
			down: 0.0
			up:   math.f64_from_bits(min_subnormal_bits)
			rn:   0.0
		}
	}
	r := div_residual_sign(a, b, q)
	down := if (b > 0.0 && r < 0.0) || (b < 0.0 && r > 0.0) { next_down(q) } else { q }
	up := if (b > 0.0 && r > 0.0) || (b < 0.0 && r < 0.0) { next_up(q) } else { q }
	return ScalarResult{
		down:     down
		up:       up
		rn:       scalar_norm_zero(q)
		overflow: !math.is_finite(down) || !math.is_finite(up)
	}
}

// div_down computes `a / b` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_down(a f64, b f64) f64 {
	return div_rounded(a, b).down
}

// div_up computes `a / b` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_up(a f64, b f64) f64 {
	return div_rounded(a, b).up
}

fn sqrt_residual_sign(x f64, r f64) f64 {
	if x >= res_underflow_thresh {
		return math.fma(-r, r, x)
	}
	xs := math.ldexp(x, 512)
	rs := math.ldexp(r, 256)
	return math.fma(-rs, rs, xs)
}

fn sqrt_rounded(x f64) ScalarResult {
	if math.is_nan(x) || x < 0.0 {
		n := math.nan()
		return ScalarResult{
			down: n
			up:   n
			rn:   n
		}
	}
	if x == 0.0 {
		return ScalarResult{}
	}
	if math.is_inf(x, 1) {
		return ScalarResult{
			down: math.inf(1)
			up:   math.inf(1)
			rn:   math.inf(1)
		}
	}
	r := math.sqrt(x)
	res := sqrt_residual_sign(x, r)
	down := if res < 0.0 { next_down(r) } else { r }
	up := if res > 0.0 { next_up(r) } else { r }
	return ScalarResult{
		down: down
		up:   up
		rn:   r
	}
}

// sqrt_down computes `sqrt(x)` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_down(x f64) f64 {
	return sqrt_rounded(x).down
}

// sqrt_up computes `sqrt(x)` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_up(x f64) f64 {
	return sqrt_rounded(x).up
}

struct DdFloat {
	hi  f64
	lo  f64
	err f64 // rigorous upper bound on |exact_mantissa - (hi + lo)| at scale 2^exp
	exp i64
}

fn dd_from_pos_f64(x f64) DdFloat {
	m, e := math.frexp(x)
	return DdFloat{
		hi:  m
		lo:  0.0
		err: 0.0
		exp: i64(e)
	}
}

fn dd_recip(x f64) DdFloat {
	mx, ex := math.frexp(x)
	q_hi := 1.0 / mx
	r := math.fma(-q_hi, mx, 1.0)
	q_lo := r / mx
	s := q_hi + q_lo
	e := q_lo - (s - q_hi)
	m, de := math.frexp(s)
	// |r| <= 2^-53 and mx >= 0.5 => |r/mx| <= 2^-52 => rounding error of r/mx <= 2^-105 < 2^-104.
	raw_err := if r == 0.0 { 0.0 } else { math.ldexp(1.0, -104) }
	return DdFloat{
		hi:  m
		lo:  math.ldexp(e, -de)
		err: math.ldexp(raw_err, -de)
		exp: -i64(ex) + i64(de)
	}
}

fn dd_mul(a DdFloat, b DdFloat) DdFloat {
	p_hi := a.hi * b.hi
	p_err := math.fma(a.hi, b.hi, -p_hi)
	c1 := a.hi * b.lo
	c2 := a.lo * b.hi
	p_lo := p_err + (c1 + c2)
	s := p_hi + p_lo
	e := p_lo - (s - p_hi)
	m, de := math.frexp(s)
	mut new_exp := a.exp + b.exp + i64(de)
	if new_exp > 100000 {
		new_exp = 100001
	} else if new_exp < -100000 {
		new_exp = -100001
	}
	mut total_err := 0.0
	is_exact := a.err == 0.0 && b.err == 0.0 && a.lo == 0.0 && b.lo == 0.0 && p_err == 0.0
	if !is_exact {
		a_abs := add_up(math.abs(a.hi), math.abs(a.lo))
		b_abs := add_up(math.abs(b.hi), math.abs(b.lo))
		prop_err := add_up(add_up(mul_up(a_abs, b.err), mul_up(b_abs, a.err)), mul_up(a.err,
			b.err))
		// Rounding errors of c1, c2, c1+c2, p_err+(c1+c2) sum to < 2^-102 < 2^-101,
		// plus the dropped a.lo * b.lo term.
		local_err := add_up(mul_up(math.abs(a.lo), math.abs(b.lo)), math.ldexp(1.0, -101))
		total_err = add_up(prop_err, local_err)
	}
	return DdFloat{
		hi:  m
		lo:  math.ldexp(e, -de)
		err: math.ldexp(total_err, -de)
		exp: new_exp
	}
}

fn dd_pow(base_in DdFloat, n u64) DdFloat {
	mut res := DdFloat{
		hi:  0.5
		lo:  0.0
		err: 0.0
		exp: 1
	}
	mut base := base_in
	mut exp := n
	for exp > 0 {
		if (exp & 1) != 0 {
			res = dd_mul(res, base)
		}
		exp >>= 1
		if exp > 0 {
			base = dd_mul(base, base)
		}
	}
	return res
}

fn dd_subnormal_to_scalar(d DdFloat) ScalarResult {
	// Value in units of min_subnormal (2^-1074) is (d.hi + d.lo +/- d.err) * 2^k,
	// with k = d.exp + 1074 in [-1, 53]. Every subnormal (and min_normal) is an exact integer m.
	k := int(d.exp) + 1074
	u_hi := math.ldexp(d.hi, k)
	u_lo := math.ldexp(d.lo, k)
	u_err := math.ldexp(d.err, k)
	lo_u := add_down(u_hi, sub_down(u_lo, u_err))
	hi_u := add_up(u_hi, add_up(u_lo, u_err))
	m_down_f := math.floor(lo_u)
	down_val := if m_down_f <= 0.0 {
		0.0
	} else {
		math.f64_from_bits(u64(m_down_f))
	}
	m_up_f := math.ceil(hi_u)
	up_val := if m_up_f <= 0.0 {
		0.0
	} else if m_up_f > f64(u64(1) << 52) {
		math.ldexp(add_up(d.hi, add_up(d.lo, d.err)), int(d.exp))
	} else {
		math.f64_from_bits(u64(m_up_f))
	}
	// Exact single-rounded nearest integer (ties to even) using both u_hi and u_lo.
	fl := math.floor(u_hi)
	frac_hi := u_hi - fl
	diff_half := (frac_hi - 0.5) + u_lo
	mut m_rn := u64(fl)
	if diff_half > 0.0 || (diff_half == 0.0 && (m_rn & u64(1)) == 1) {
		m_rn += 1
	}
	rn_val := if m_rn == 0 {
		0.0
	} else if m_rn > (u64(1) << 52) {
		math.ldexp(d.hi, int(d.exp))
	} else {
		math.f64_from_bits(m_rn)
	}
	return ScalarResult{
		down:     down_val
		up:       up_val
		rn:       rn_val
		overflow: false
	}
}

fn dd_to_scalar(d DdFloat) ScalarResult {
	max_f := math.f64_from_bits(max_f64_bits)
	min_sub := math.f64_from_bits(min_subnormal_bits)
	if d.exp > 1025 {
		return ScalarResult{
			down:     max_f
			up:       math.inf(1)
			rn:       math.inf(1)
			overflow: true
		}
	}
	if d.exp == 1025 {
		lo_sum := add_down(d.hi, sub_down(d.lo, d.err))
		down_val := if lo_sum <= 0.0 {
			0.0
		} else if lo_sum >= 0.5 {
			max_f
		} else {
			v := math.ldexp(lo_sum, 1025)
			if v > max_f { max_f } else { v }
		}
		return ScalarResult{
			down:     down_val
			up:       math.inf(1)
			rn:       math.inf(1)
			overflow: true
		}
	}
	if d.exp < -1075 {
		return ScalarResult{
			down: 0.0
			up:   min_sub
			rn:   0.0
		}
	}
	lo_delta := sub_down(d.lo, d.err)
	hi_delta := add_up(d.lo, d.err)
	lo_sum := add_down(d.hi, lo_delta)
	hi_sum := add_up(d.hi, hi_delta)
	if d.exp == 1024 {
		rn_val := math.ldexp(d.hi, 1024)
		if lo_sum >= 1.0 {
			return ScalarResult{
				down:     max_f
				up:       math.inf(1)
				rn:       math.inf(1)
				overflow: true
			}
		}
		down_val := if lo_sum <= 0.0 { 0.0 } else { math.ldexp(lo_sum, 1024) }
		if hi_sum >= 1.0 {
			return ScalarResult{
				down:     down_val
				up:       math.inf(1)
				rn:       rn_val
				overflow: true
			}
		}
		return ScalarResult{
			down:     down_val
			up:       math.ldexp(hi_sum, 1024)
			rn:       rn_val
			overflow: false
		}
	}
	if d.exp <= -1022 || (d.exp == -1021 && lo_sum < 0.5) {
		return dd_subnormal_to_scalar(d)
	}
	down_val := if lo_sum <= 0.0 { 0.0 } else { math.ldexp(lo_sum, int(d.exp)) }
	up_val := math.ldexp(hi_sum, int(d.exp))
	rn_val := math.ldexp(d.hi, int(d.exp))
	return ScalarResult{
		down:     down_val
		up:       up_val
		rn:       rn_val
		overflow: !math.is_finite(up_val)
	}
}

fn pow_pos_rounded(x f64, n u64) ScalarResult {
	if n == 0 {
		return ScalarResult{
			down: 1.0
			up:   1.0
			rn:   1.0
		}
	}
	if x == 0.0 {
		return ScalarResult{}
	}
	if math.is_inf(x, 1) {
		return ScalarResult{
			down: math.inf(1)
			up:   math.inf(1)
			rn:   math.inf(1)
		}
	}
	if n == 1 {
		return ScalarResult{
			down: x
			up:   x
			rn:   x
		}
	}
	if n == 2 {
		return mul_rounded(x, x)
	}
	return dd_to_scalar(dd_pow(dd_from_pos_f64(x), n))
}

fn pow_neg_pos_rounded(x f64, n u64) ScalarResult {
	if n == 0 {
		return ScalarResult{
			down: 1.0
			up:   1.0
			rn:   1.0
		}
	}
	if math.is_inf(x, 1) {
		return ScalarResult{}
	}
	if n == 1 {
		return div_rounded(1.0, x)
	}
	return dd_to_scalar(dd_pow(dd_recip(x), n))
}
