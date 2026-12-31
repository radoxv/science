// Module sparse provides explicit-policy sparse matrix formats (`Coo`, `Csr`, `Csc`),
// bounded triplet assembly (`SparseBuilder`), dense `tensor.Tensor[f64]` conversion,
// sparse matrix norms, and algebraic preconditioners (`Preconditioner`).
module sparse

import base.errors
import base.resources
import kernels
import kernels.numeric
import math
import memory

// Stable local error codes for module science.sparse (230500..230999).
pub const err_invalid_policy = 230501
pub const err_uninitialized = 230502
pub const err_invalid_shape = 230503
pub const err_out_of_bounds = 230504
pub const err_invalid_structure = 230505
pub const err_duplicate_entry = 230506
pub const err_nan_or_inf = 230507
pub const err_shape_mismatch = 230508
pub const err_overlap_denied = 230509
pub const err_singular_pivot = 230510
pub const err_limit_exceeded = 230511
pub const err_overflow = 230512
pub const err_allocation_failed = 230513
pub const err_unsupported_device = 230514

fn map_alloc_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_overflow, resources.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'sparse allocation size overflow')
		}
		memory.err_limit_exceeded, resources.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sparse allocation budget exceeded')
		}
		memory.err_invalid_size {
			errors.new_literal(err_invalid_shape, .invalid_input, 'invalid sparse buffer size')
		}
		resources.err_closed, resources.err_uninitialized, resources.err_invalid_limit,
		resources.err_invalid_amount {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid or closed sparse allocation budget')
		}
		else {
			errors.new_literal(err_allocation_failed, .unavailable, 'sparse buffer allocation failed')
		}
	}
}

fn alloc_buf[T](count int) !memory.Buffer[T] {
	if buf := memory.buffer[T](count) {
		return buf
	} else {
		return map_alloc_error(err)
	}
}

fn alloc_buf_with_budget[T](count int, mut budget resources.Budget) !memory.Buffer[T] {
	if buf := memory.buffer_with_budget[T](count, mut budget) {
		return buf
	} else {
		return map_alloc_error(err)
	}
}

fn checked_compressed_ptr_len(dim int) !int {
	if dim <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	if dim == max_int || !memory.check_array_metadata_cap(dim + 1, u64(sizeof(int))) {
		return errors.new_literal(err_overflow, .invalid_input, 'sparse matrix dimension overflow')
	}
	return dim + 1
}

fn check_slice_overlap_f64(x []f64, dst []f64, policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if policy == .forbid_overlap && f64_slices_overlap(x, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping x and dst denied by policy')
	}
}

fn f64_slices_overlap(x []f64, dst []f64) bool {
	if x.len == 0 || dst.len == 0 {
		return false
	}
	x_start := u64(x.data)
	dst_start := u64(dst.data)
	return if x_start <= dst_start {
		dst_start - x_start < u64(x.len) * u64(sizeof(f64))
	} else {
		x_start - dst_start < u64(dst.len) * u64(sizeof(f64))
	}
}

// Non-owning writable header for the duration of a kernel. Do not free or grow it.
fn borrow_f64_dst(dst []f64) []f64 {
	return array{
		data:         dst.data
		len:          dst.len
		cap:          dst.len
		element_size: int(sizeof(f64))
	}
}

@[inline]
fn spmv_scaled(sum f64, dst []f64, index int, cfg SpMvConfig) f64 {
	mut value := cfg.alpha * sum
	if cfg.beta != 0.0 {
		value += cfg.beta * dst[index]
	}
	return value
}

fn spmv_empty_into(mut dst []f64, cfg SpMvConfig, output_error string) ! {
	if cfg.nan_policy == .reject && cfg.beta != 0.0 {
		for i in 0 .. dst.len {
			if !math.is_finite(spmv_scaled(0.0, dst, i, cfg)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, output_error)
			}
		}
	}
	for i in 0 .. dst.len {
		dst[i] = spmv_scaled(0.0, dst, i, cfg)
	}
}

fn spmv_strict_sum(acc numeric.Accumulator, sum_error string) !f64 {
	return acc.sum() or {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, sum_error)
	}
}

fn spmv_finish_strict(accs []numeric.Accumulator, mut dst []f64, cfg SpMvConfig, sum_error string, output_error string) ! {
	if cfg.nan_policy == .reject {
		// Preserve sum error precedence over scaling errors.
		for acc in accs {
			_ = spmv_strict_sum(acc, sum_error)!
		}
		for i, acc in accs {
			if !math.is_finite(spmv_scaled(spmv_strict_sum(acc, sum_error)!, dst, i, cfg)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, output_error)
			}
		}
	}
	for i, acc in accs {
		dst[i] = spmv_scaled(spmv_strict_sum(acc, sum_error)!, dst, i, cfg)
	}
}

fn spmv_finish_approx(mut sums []f64, mut dst []f64, cfg SpMvConfig, staged bool, output_error string) ! {
	for i in 0 .. sums.len {
		value := spmv_scaled(sums[i], dst, i, cfg)
		if cfg.nan_policy == .reject && !math.is_finite(value) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, output_error)
		}
		sums[i] = value
	}
	if staged {
		for i in 0 .. dst.len {
			dst[i] = sums[i]
		}
	}
}

fn validate_finite_slice(vals []f64, policy kernels.NanPolicy) ! {
	if policy != .reject {
		return
	}
	for v in vals {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
		}
	}
}

fn find_sorted_int(buf &memory.Buffer[int], start int, end int, target int) !int {
	mut lo := start
	mut hi := end
	for lo < hi {
		mid := lo + (hi - lo) / 2
		v := buf.at(mid)!
		if v == target {
			return mid
		}
		if v < target {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return -1
}

// DuplicatePolicy controls how duplicate `(row, col)` triplets are normalized.
// Zero value `.unset` fails closed.
pub enum DuplicatePolicy {
	unset
	sum
	replace
	reject
}

// ZeroDropPolicy controls whether zero or near-zero entries are pruned during
// sparse format normalization. Zero value `.unset` fails closed.
pub enum ZeroDropPolicy {
	unset
	keep
	drop_exact_zero
	drop_below_tol
}

// PreconditionerKind selects an explicit algebraic preconditioner for square
// CSR matrices. Zero value `.unset` fails closed.
pub enum PreconditionerKind {
	unset
	identity
	jacobi
	ssor
	ilu0
}

// Triplet represents a single `(row, col, val)` coordinate entry.
pub struct Triplet {
pub:
	row int
	col int
	val f64
}

// BuilderConfig defines explicit shape, entry ceiling, duplicate aggregation,
// zero-drop, and NaN policies for `SparseBuilder`. Zero value fails closed.
pub struct BuilderConfig {
pub:
	rows             int
	cols             int
	max_entries      int
	duplicate_policy DuplicatePolicy
	zero_drop        ZeroDropPolicy
	drop_tol         f64
	nan_policy       kernels.NanPolicy
}

// validate verifies that all dimensions, limits, policies, and tolerances in c
// are explicitly configured and well-formed.
pub fn (c BuilderConfig) validate() ! {
	if c.rows <= 0 || c.cols <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	if c.max_entries <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_entries must be positive')
	}
	if c.duplicate_policy == .unset || c.zero_drop == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in BuilderConfig')
	}
	if !math.is_finite(c.drop_tol) || c.drop_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_tol must be finite and non-negative')
	}
	if c.zero_drop == .drop_below_tol && c.drop_tol == 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_below_tol requires positive drop_tol')
	}
	if c.zero_drop != .drop_below_tol && c.drop_tol != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_tol must be 0.0 unless zero_drop is drop_below_tol')
	}
}

// strict_builder_config returns a validated preset with `.sum` duplicate
// aggregation, `.drop_exact_zero`, and `.reject` NaN handling.
pub fn strict_builder_config(rows int, cols int, max_entries int) !BuilderConfig {
	cfg := BuilderConfig{
		rows:             rows
		cols:             cols
		max_entries:      max_entries
		duplicate_policy: .sum
		zero_drop:        .drop_exact_zero
		drop_tol:         0.0
		nan_policy:       .reject
	}
	cfg.validate()!
	return cfg
}

// SpMvConfig defines floating-point evaluation, NaN handling, slice aliasing,
// and `dst = alpha * op(A) * x + beta * dst` scaling policies. Zero value fails closed.
pub struct SpMvConfig {
pub:
	fp_mode      kernels.FpMode
	nan_policy   kernels.NanPolicy
	alias_policy memory.AliasPolicy
	alpha        f64
	beta         f64
}

// validate verifies that all policies in c are explicitly set and scalars are
// finite under `.reject`.
pub fn (c SpMvConfig) validate() ! {
	if c.fp_mode == .unset || c.nan_policy == .unset || c.alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in SpMvConfig')
	}
	if c.nan_policy == .reject && (!math.is_finite(c.alpha) || !math.is_finite(c.beta)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite alpha or beta under reject policy')
	}
}

// strict_spmv_config returns an explicit preset for `dst = A * x` with strict
// floating-point mode, NaN rejection, and strict non-overlapping buffers.
pub fn strict_spmv_config() SpMvConfig {
	return SpMvConfig{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         0.0
	}
}

// PreconditionerConfig selects preconditioner kind, pivot singularity tolerance,
// SSOR relaxation factor `omega`, and NaN policy. Zero value fails closed.
pub struct PreconditionerConfig {
pub:
	kind       PreconditionerKind
	pivot_tol  f64
	omega      f64
	nan_policy kernels.NanPolicy
}

// validate checks preconditioner policy, pivot tolerance, and relaxation bounds.
pub fn (c PreconditionerConfig) validate() ! {
	if c.kind == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset kind or nan_policy in PreconditionerConfig')
	}
	if !math.is_finite(c.pivot_tol) || c.pivot_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'pivot_tol must be finite and non-negative')
	}
	if c.kind == .ssor {
		if !math.is_finite(c.omega) || c.omega <= 0.0 || c.omega >= 2.0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'ssor omega must lie strictly in (0, 2)')
		}
	} else if !math.is_finite(c.omega) || c.omega != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'omega must be 0.0 for non-ssor preconditioners')
	}
}

// strict_jacobi_config returns a validated Jacobi preconditioner preset.
pub fn strict_jacobi_config(pivot_tol f64) !PreconditionerConfig {
	cfg := PreconditionerConfig{
		kind:       .jacobi
		pivot_tol:  pivot_tol
		omega:      0.0
		nan_policy: .reject
	}
	cfg.validate()!
	return cfg
}

// strict_ssor_config returns a validated SSOR preconditioner preset with `0 < omega < 2`.
pub fn strict_ssor_config(omega f64, pivot_tol f64) !PreconditionerConfig {
	cfg := PreconditionerConfig{
		kind:       .ssor
		pivot_tol:  pivot_tol
		omega:      omega
		nan_policy: .reject
	}
	cfg.validate()!
	return cfg
}

// strict_ilu0_config returns a validated zero-fill ILU(0) preconditioner preset.
pub fn strict_ilu0_config(pivot_tol f64) !PreconditionerConfig {
	cfg := PreconditionerConfig{
		kind:       .ilu0
		pivot_tol:  pivot_tol
		omega:      0.0
		nan_policy: .reject
	}
	cfg.validate()!
	return cfg
}
