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

// add_down computes `a + b` rounded toward `-Inf` via magnitude-ordered FastTwoSum EFT.
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_down(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) {
		return math.nan()
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if (math.is_inf(a, 1) && math.is_inf(b, -1))
			|| (math.is_inf(a, -1) && math.is_inf(b, 1)) {
			return math.nan()
		}
		return if math.is_inf(a, 1) || math.is_inf(b, 1) { math.inf(1) } else { math.inf(-1) }
	}
	mut x := a
	mut y := b
	if math.abs(y) > math.abs(x) {
		x = b
		y = a
	}
	s := x + y
	if math.is_inf(s, 1) {
		return math.f64_from_bits(max_f64_bits)
	}
	if math.is_inf(s, -1) {
		return math.inf(-1)
	}
	z := s - x
	e := y - z
	if e < 0.0 {
		return next_down(s)
	}
	return if s == 0.0 { 0.0 } else { s }
}

// add_up computes `a + b` rounded toward `+Inf` via magnitude-ordered FastTwoSum EFT.
// Returns `-max_f64` on negative finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_up(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) {
		return math.nan()
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if (math.is_inf(a, 1) && math.is_inf(b, -1))
			|| (math.is_inf(a, -1) && math.is_inf(b, 1)) {
			return math.nan()
		}
		return if math.is_inf(a, 1) || math.is_inf(b, 1) { math.inf(1) } else { math.inf(-1) }
	}
	mut x := a
	mut y := b
	if math.abs(y) > math.abs(x) {
		x = b
		y = a
	}
	s := x + y
	if math.is_inf(s, 1) {
		return math.inf(1)
	}
	if math.is_inf(s, -1) {
		return -math.f64_from_bits(max_f64_bits)
	}
	z := s - x
	e := y - z
	if e > 0.0 {
		return next_up(s)
	}
	return if s == 0.0 { 0.0 } else { s }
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

// mul_down computes `a * b` rounded toward `-Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `0 * Inf`.
pub fn mul_down(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) {
		return math.nan()
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if a == 0.0 || b == 0.0 {
			return math.nan()
		}
		return if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
	}
	if a == 0.0 || b == 0.0 {
		return 0.0
	}
	p := a * b
	if math.is_inf(p, 1) {
		return math.f64_from_bits(max_f64_bits)
	}
	if math.is_inf(p, -1) {
		return math.inf(-1)
	}
	if p == 0.0 {
		return if (a < 0.0) != (b < 0.0) {
			-math.f64_from_bits(min_subnormal_bits)
		} else {
			0.0
		}
	}
	if mul_residual_sign(a, b, p) < 0.0 {
		return next_down(p)
	}
	return p
}

// mul_up computes `a * b` rounded toward `+Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
pub fn mul_up(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) {
		return math.nan()
	}
	if math.is_inf(a, 0) || math.is_inf(b, 0) {
		if a == 0.0 || b == 0.0 {
			return math.nan()
		}
		return if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
	}
	if a == 0.0 || b == 0.0 {
		return 0.0
	}
	p := a * b
	if math.is_inf(p, 1) {
		return math.inf(1)
	}
	if math.is_inf(p, -1) {
		return -math.f64_from_bits(max_f64_bits)
	}
	if p == 0.0 {
		return if (a < 0.0) != (b < 0.0) {
			0.0
		} else {
			math.f64_from_bits(min_subnormal_bits)
		}
	}
	if mul_residual_sign(a, b, p) > 0.0 {
		return next_up(p)
	}
	return p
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

// div_down computes `a / b` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_down(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) || b == 0.0 {
		return math.nan()
	}
	if math.is_inf(a, 0) && math.is_inf(b, 0) {
		return math.nan()
	}
	if math.is_inf(a, 0) {
		return if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
	}
	if math.is_inf(b, 0) || a == 0.0 {
		return 0.0
	}
	q := a / b
	if math.is_inf(q, 1) {
		return math.f64_from_bits(max_f64_bits)
	}
	if math.is_inf(q, -1) {
		return math.inf(-1)
	}
	if q == 0.0 {
		return if (a < 0.0) != (b < 0.0) {
			-math.f64_from_bits(min_subnormal_bits)
		} else {
			0.0
		}
	}
	r := div_residual_sign(a, b, q)
	if (b > 0.0 && r < 0.0) || (b < 0.0 && r > 0.0) {
		return next_down(q)
	}
	return q
}

// div_up computes `a / b` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_up(a f64, b f64) f64 {
	if math.is_nan(a) || math.is_nan(b) || b == 0.0 {
		return math.nan()
	}
	if math.is_inf(a, 0) && math.is_inf(b, 0) {
		return math.nan()
	}
	if math.is_inf(a, 0) {
		return if (a < 0.0) != (b < 0.0) { math.inf(-1) } else { math.inf(1) }
	}
	if math.is_inf(b, 0) || a == 0.0 {
		return 0.0
	}
	q := a / b
	if math.is_inf(q, 1) {
		return math.inf(1)
	}
	if math.is_inf(q, -1) {
		return -math.f64_from_bits(max_f64_bits)
	}
	if q == 0.0 {
		return if (a < 0.0) != (b < 0.0) {
			0.0
		} else {
			math.f64_from_bits(min_subnormal_bits)
		}
	}
	r := div_residual_sign(a, b, q)
	if (b > 0.0 && r > 0.0) || (b < 0.0 && r < 0.0) {
		return next_up(q)
	}
	return q
}

fn sqrt_residual_sign(x f64, r f64) f64 {
	if x >= res_underflow_thresh {
		return math.fma(-r, r, x)
	}
	xs := math.ldexp(x, 512)
	rs := math.ldexp(r, 256)
	return math.fma(-rs, rs, xs)
}

// sqrt_down computes `sqrt(x)` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_down(x f64) f64 {
	if math.is_nan(x) || x < 0.0 {
		return math.nan()
	}
	if x == 0.0 || math.is_inf(x, 1) {
		return x
	}
	r := math.sqrt(x)
	if sqrt_residual_sign(x, r) < 0.0 {
		return next_down(r)
	}
	return r
}

// sqrt_up computes `sqrt(x)` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_up(x f64) f64 {
	if math.is_nan(x) || x < 0.0 {
		return math.nan()
	}
	if x == 0.0 || math.is_inf(x, 1) {
		return x
	}
	r := math.sqrt(x)
	if sqrt_residual_sign(x, r) > 0.0 {
		return next_up(r)
	}
	return r
}
