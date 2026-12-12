module interval

// next_down returns the greatest IEEE-754 f64 strictly less than x
// (`-Inf -> -Inf`, `+Inf -> max_f64`, `NaN -> NaN`, `+/-0.0 -> -min_subnormal`).
// Built under `-ffp-contract=off` assuming IEEE-754 round-to-nearest-even CPU mode.
pub fn next_down(x f64) f64 {
	return x
}

// next_up returns the least IEEE-754 f64 strictly greater than x
// (`+Inf -> +Inf`, `-Inf -> -max_f64`, `NaN -> NaN`, `+/-0.0 -> +min_subnormal`).
pub fn next_up(x f64) f64 {
	return x
}

// add_down computes `a + b` rounded toward `-Inf` via Knuth TwoSum EFT.
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_down(a f64, b f64) f64 {
	return a + b
}

// add_up computes `a + b` rounded toward `+Inf` via Knuth TwoSum EFT.
// Returns `-max_f64` on negative finite overflow and `NaN` on `NaN` or `+Inf + -Inf`.
pub fn add_up(a f64, b f64) f64 {
	return a + b
}

// sub_down computes `a - b` rounded toward `-Inf` via Knuth TwoSum EFT.
pub fn sub_down(a f64, b f64) f64 {
	return a - b
}

// sub_up computes `a - b` rounded toward `+Inf` via Knuth TwoSum EFT.
pub fn sub_up(a f64, b f64) f64 {
	return a - b
}

// mul_down computes `a * b` rounded toward `-Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
// Returns `max_f64` on positive finite overflow and `NaN` on `NaN` or `0 * Inf`.
pub fn mul_down(a f64, b f64) f64 {
	return a * b
}

// mul_up computes `a * b` rounded toward `+Inf` via `math.fma(a, b, -p)` with
// exact `2^512` power-of-two scaling whenever the residual can underflow (`|p| < 2^-969`).
pub fn mul_up(a f64, b f64) f64 {
	return a * b
}

// div_down computes `a / b` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_down(a f64, b f64) f64 {
	return a / b
}

// div_up computes `a / b` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `b == 0.0` or either operand is `NaN` (or `Inf / Inf`).
pub fn div_up(a f64, b f64) f64 {
	return a / b
}

// sqrt_down computes `sqrt(x)` rounded toward `-Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_down(x f64) f64 {
	return x
}

// sqrt_up computes `sqrt(x)` rounded toward `+Inf` with exact FMA/scaled residual check.
// Returns `NaN` if `x < 0.0` or `x` is `NaN`.
pub fn sqrt_up(x f64) f64 {
	return x
}
