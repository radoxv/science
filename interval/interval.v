// Module interval provides pure-value IEEE-754 f64 interval arithmetic with
// software-verified outward rounding (Error-Free Transformations + bit-level
// ULP stepping, zero global FPU state mutation), explicit overflow and
// division-by-zero policies, interval Newton contraction, and deterministic
// `Uncertainty` strictly separated from probabilistic error models.
module interval

import base.errors
import math

// Stable local error codes for module science.interval (231500..231999).
pub const err_invalid_policy = 231501
pub const err_uninitialized = 231502
pub const err_invalid_bounds = 231503
pub const err_empty_interval = 231504
pub const err_division_by_zero = 231505
pub const err_overflow = 231506
pub const err_domain_error = 231507
pub const err_method_mismatch = 231508
pub const err_length_mismatch = 231509

const err_stub_not_impl = 230499

// RoundingMode selects directed rounding semantics for interval operations.
// Zero value `.unset` fails closed. Only `.outward` guarantees enclosure.
pub enum RoundingMode {
	unset
	outward
	inward
	nearest
}

// OverflowPolicy controls how arithmetic exceeding finite f64 range is handled.
// Zero value `.unset` fails closed.
pub enum OverflowPolicy {
	unset
	reject
	saturate_inf
}

// DivZeroPolicy controls division when the divisor interval contains zero.
// Zero value `.unset` fails closed.
pub enum DivZeroPolicy {
	unset
	reject
	extended
}

// EnclosureStatus explicitly describes the soundness status of a `Bound`.
// Zero value `.unset` is invalid.
pub enum EnclosureStatus {
	unset
	exact
	enclosed
	overflow_extended
	empty_domain
	non_enclosing
}

// IntervalPolicy bundles directed rounding, overflow, and division-by-zero
// policies explicitly. Zero value `IntervalPolicy{}` fails `validate()`.
pub struct IntervalPolicy {
pub:
	rounding        RoundingMode
	overflow_policy OverflowPolicy
	div_zero_policy DivZeroPolicy
}

// validate verifies that all policy enums in p are explicitly set.
pub fn (p IntervalPolicy) validate() ! {
	if p.rounding == .unset || p.overflow_policy == .unset || p.div_zero_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in IntervalPolicy')
	}
}

// strict_outward_policy returns the verified outward-rounding preset that fails
// closed on finite overflow and division by intervals containing zero.
pub fn strict_outward_policy() IntervalPolicy {
	return IntervalPolicy{
		rounding:        .outward
		overflow_policy: .reject
		div_zero_policy: .reject
	}
}

// extended_outward_policy returns the verified outward-rounding preset that
// saturates overflow to +/-Inf and supports extended division containing zero.
pub fn extended_outward_policy() IntervalPolicy {
	return IntervalPolicy{
		rounding:        .outward
		overflow_policy: .saturate_inf
		div_zero_policy: .extended
	}
}

enum IntervalState {
	unset
	empty_set
	non_empty
}

// Interval represents an explicit closed real interval `[lo, hi]` (with `lo <= hi`)
// or the explicit empty set. Zero value `Interval{}` is uninitialized (`is_valid() == false`)
// and fails closed. Pure value type (0 heap allocations).
pub struct Interval {
	lo_val f64
	hi_val f64
	state  IntervalState
}

// Bound pairs an `Interval` outcome with its `RoundingMode`, `EnclosureStatus`,
// and explicit overflow / division-by-zero indicators. Private fields prevent
// external callers from forging an enclosure guarantee. Pure value type.
pub struct Bound {
	val      Interval
	round    RoundingMode
	stat     EnclosureStatus
	ovf      bool
	div_zero bool
	valid    bool
}

// is_valid reports whether b was produced by an interval operation.
pub fn (b Bound) is_valid() bool {
	return b.valid && b.val.is_valid() && b.round != .unset && b.stat != .unset
}

// interval returns the underlying `Interval` held by b.
pub fn (b Bound) interval() Interval {
	return b.val
}

// rounding returns the RoundingMode used to compute b.
pub fn (b Bound) rounding() RoundingMode {
	return if b.valid { b.round } else { .unset }
}

// status returns the EnclosureStatus of b.
pub fn (b Bound) status() EnclosureStatus {
	return if b.valid { b.stat } else { .unset }
}

// overflowed reports whether finite overflow occurred during computation of b.
pub fn (b Bound) overflowed() bool {
	return b.valid && b.ovf
}

// division_by_zero reports whether the divisor contained zero during computation of b.
pub fn (b Bound) division_by_zero() bool {
	return b.valid && b.div_zero
}

// is_enclosure_guaranteed reports true only when b is valid, rounded `.outward`,
// and carries an enclosing status (`.exact`, `.enclosed`, `.overflow_extended`,
// or `.empty_domain`).
pub fn (b Bound) is_enclosure_guaranteed() bool {
	if !b.is_valid() || b.round != .outward {
		return false
	}
	return b.stat == .exact || b.stat == .enclosed || b.stat == .overflow_extended
		|| b.stat == .empty_domain
}

// SplitBound represents an IEEE-1788 extended division result carrying one or
// two disjoint intervals together with unforgeable rounding and enclosure status.
// Pure value type (0 heap allocations).
pub struct SplitBound {
	first_iv  Interval
	second_iv Interval
	split     bool
	round     RoundingMode
	stat      EnclosureStatus
	ovf       bool
	div_zero  bool
	valid     bool
}

// is_valid reports whether sb was produced by `div_split`.
pub fn (sb SplitBound) is_valid() bool {
	return sb.valid && sb.first_iv.is_valid() && sb.second_iv.is_valid() && sb.round != .unset
		&& sb.stat != .unset
}

// first returns the primary result Interval (or `empty()` when empty domain).
pub fn (sb SplitBound) first() Interval {
	return sb.first_iv
}

// second returns the second disjoint Interval when `is_split()`, or `empty()` otherwise.
pub fn (sb SplitBound) second() Interval {
	return sb.second_iv
}

// is_split reports whether the result consists of two disjoint non-empty intervals.
pub fn (sb SplitBound) is_split() bool {
	return sb.valid && sb.split
}

// rounding returns the RoundingMode used to compute sb.
pub fn (sb SplitBound) rounding() RoundingMode {
	return if sb.valid { sb.round } else { .unset }
}

// status returns the EnclosureStatus of sb.
pub fn (sb SplitBound) status() EnclosureStatus {
	return if sb.valid { sb.stat } else { .unset }
}

// is_enclosure_guaranteed reports true only when sb is valid, rounded `.outward`,
// and carries an enclosing status.
pub fn (sb SplitBound) is_enclosure_guaranteed() bool {
	if !sb.is_valid() || sb.round != .outward {
		return false
	}
	return sb.stat == .exact || sb.stat == .enclosed || sb.stat == .overflow_extended
		|| sb.stat == .empty_domain
}

// new constructs a finite bounded closed Interval `[lo, hi]` with `lo <= hi`.
// Rejects NaN, +/-Inf, or `lo > hi`.
pub fn new(lo f64, hi f64) !Interval {
	if !math.is_finite(lo) || !math.is_finite(hi) || lo > hi {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'interval bounds must be finite with lo <= hi')
	}
	lo_norm := if lo == 0.0 { 0.0 } else { lo }
	hi_norm := if hi == 0.0 { 0.0 } else { hi }
	return Interval{
		lo_val: lo_norm
		hi_val: hi_norm
		state:  .non_empty
	}
}

// new_extended constructs a closed Interval `[lo, hi]` permitting `-Inf` lower
// and `+Inf` upper bounds. Rejects NaN, `[+Inf, +Inf]`, `[-Inf, -Inf]`, or `lo > hi`.
pub fn new_extended(lo f64, hi f64) !Interval {
	if math.is_nan(lo) || math.is_nan(hi) || lo > hi {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'invalid extended interval bounds')
	}
	if math.is_inf(lo, 1) || math.is_inf(hi, -1) {
		return errors.new_literal(err_invalid_bounds, .invalid_input, 'degenerate infinite interval bounds')
	}
	lo_norm := if lo == 0.0 { 0.0 } else { lo }
	hi_norm := if hi == 0.0 { 0.0 } else { hi }
	return Interval{
		lo_val: lo_norm
		hi_val: hi_norm
		state:  .non_empty
	}
}

// point constructs a degenerate finite point Interval `[x, x]`.
pub fn point(x f64) !Interval {
	return new(x, x)
}

// empty returns the explicit empty Interval set.
pub fn empty() Interval {
	return Interval{
		state: .empty_set
	}
}

// entire returns the extended interval `[-Inf, +Inf]`.
pub fn entire() Interval {
	return Interval{
		lo_val: math.inf(-1)
		hi_val: math.inf(1)
		state:  .non_empty
	}
}

// is_valid reports whether iv is explicitly constructed (empty or non-empty).
pub fn (iv Interval) is_valid() bool {
	return iv.state != .unset
}

// is_empty reports whether iv is the explicit empty set.
pub fn (iv Interval) is_empty() bool {
	return iv.state == .empty_set
}

// is_point reports whether iv is finite, non-empty, and `lo == hi`.
pub fn (iv Interval) is_point() bool {
	return iv.state == .non_empty && math.is_finite(iv.lo_val) && iv.lo_val == iv.hi_val
}

// is_bounded reports whether iv is non-empty with finite endpoints.
pub fn (iv Interval) is_bounded() bool {
	return iv.state == .non_empty && math.is_finite(iv.lo_val) && math.is_finite(iv.hi_val)
}

// lo returns the lower endpoint of non-empty iv.
pub fn (iv Interval) lo() !f64 {
	if iv.state == .unset {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.state == .empty_set {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no lower endpoint')
	}
	return iv.lo_val
}

// hi returns the upper endpoint of non-empty iv.
pub fn (iv Interval) hi() !f64 {
	if iv.state == .unset {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized interval')
	}
	if iv.state == .empty_set {
		return errors.new_literal(err_empty_interval, .invalid_input, 'empty interval has no upper endpoint')
	}
	return iv.hi_val
}

// contains reports whether finite real `x` belongs to non-empty `iv`.
// Always returns `false` for NaN, `+Inf`, and `-Inf`.
pub fn (iv Interval) contains(x f64) bool {
	if iv.state != .non_empty || !math.is_finite(x) {
		return false
	}
	return x >= iv.lo_val && x <= iv.hi_val
}

// contains_zero reports whether `0.0` belongs to `iv`.
pub fn (iv Interval) contains_zero() bool {
	return iv.contains(0.0)
}

// subset_of reports whether every element of `iv` belongs to `other` (empty is subset of any valid interval).
pub fn (iv Interval) subset_of(other Interval) bool {
	if !iv.is_valid() || !other.is_valid() {
		return false
	}
	if iv.state == .empty_set {
		return true
	}
	if other.state == .empty_set {
		return false
	}
	return iv.lo_val >= other.lo_val && iv.hi_val <= other.hi_val
}

// overlaps reports whether `iv` and `other` share at least one real point.
pub fn (iv Interval) overlaps(other Interval) bool {
	if iv.state != .non_empty || other.state != .non_empty {
		return false
	}
	return iv.lo_val <= other.hi_val && other.lo_val <= iv.hi_val
}

// equal reports exact mathematical set equality between two valid intervals.
pub fn (iv Interval) equal(other Interval) bool {
	if !iv.is_valid() || !other.is_valid() {
		return false
	}
	if iv.state != other.state {
		return false
	}
	if iv.state == .empty_set {
		return true
	}
	return iv.lo_val == other.lo_val && iv.hi_val == other.hi_val
}
