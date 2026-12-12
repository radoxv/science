module sparse

import base.errors
import kernels
import memory
import tensor

// Csc is an owned Compressed Sparse Column matrix enforcing monotonic column
// offsets and strictly ascending unique row indices within every column.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Csc {
mut:
	n_rows      int
	n_cols      int
	n_nnz       int
	col_ptr     memory.Buffer[int]
	row_idx     memory.Buffer[int]
	values      memory.Buffer[f64]
	has_entries bool
	initialized bool
}

// new_csc constructs a validated Csc matrix from explicit CSC arrays.
// Zero-entry matrices (`nnz == 0`) are valid and do not allocate entry buffers.
pub fn new_csc(rows int, cols int, col_ptr []int, row_idx []int, values []f64, nan_policy kernels.NanPolicy) !Csc {
	_ = rows
	_ = cols
	_ = col_ptr
	_ = row_idx
	_ = values
	_ = nan_policy
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether m holds a live initialized Csc matrix.
pub fn (m &Csc) is_valid() bool {
	return m.initialized && m.n_rows > 0 && m.n_cols > 0
}

// rows returns the row count of m (0 if uninitialized).
pub fn (m &Csc) rows() int {
	return if m.is_valid() { m.n_rows } else { 0 }
}

// cols returns the column count of m (0 if uninitialized).
pub fn (m &Csc) cols() int {
	return if m.is_valid() { m.n_cols } else { 0 }
}

// nnz returns the stored entry count of m (0 if uninitialized).
pub fn (m &Csc) nnz() int {
	return if m.is_valid() { m.n_nnz } else { 0 }
}

// size_bytes returns the byte footprint of the backing CSC buffers (0 if uninitialized).
pub fn (m &Csc) size_bytes() u64 {
	if !m.is_valid() {
		return 0
	}
	return u64(m.n_cols + 1) * u64(sizeof(int)) + u64(m.n_nnz) * (u64(sizeof(int)) + u64(sizeof(f64)))
}

// get returns the entry at `(row, col)` (0.0 when structurally absent) in O(log col_nnz).
pub fn (m &Csc) get(row int, col int) !f64 {
	_ = row
	_ = col
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// mul_vec_into computes `dst = cfg.alpha * (m * x) + cfg.beta * dst` error-atomically.
// When `cfg.beta == 0.0` (including `-0.0`), overwrites `dst` without reading prior values.
pub fn (m &Csc) mul_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	_ = x
	_ = dst
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// mul_vec allocates and returns `tensor.Tensor[f64]` holding `cfg.alpha * (m * x)`.
pub fn (m &Csc) mul_vec(x []f64, cfg SpMvConfig) !tensor.Tensor[f64] {
	_ = x
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// to_csr converts m into an equivalent canonical Csr matrix.
pub fn (m &Csc) to_csr() !Csr {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// to_dense materializes m into a dense 2D `tensor.Tensor[f64]`.
pub fn (m &Csc) to_dense(order tensor.MemoryOrder) !tensor.Tensor[f64] {
	_ = order
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases all buffers owned by m idempotently.
pub fn (mut m Csc) destroy() {
	m.col_ptr.destroy()
	if m.has_entries {
		m.row_idx.destroy()
		m.values.destroy()
	}
	m = Csc{}
}
