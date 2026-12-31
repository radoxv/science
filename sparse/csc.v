module sparse

import base.errors
import kernels
import kernels.numeric
import math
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
	if rows <= 0 || cols <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	ptr_len := checked_compressed_ptr_len(cols)!
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if col_ptr.len != ptr_len || row_idx.len != values.len {
		return errors.new_literal(err_invalid_structure, .invalid_input, 'invalid csc array lengths')
	}
	nnz := row_idx.len
	if col_ptr[0] != 0 || col_ptr[cols] != nnz {
		return errors.new_literal(err_invalid_structure, .invalid_input, 'invalid csc col_ptr endpoints')
	}
	for c := 0; c < cols; c++ {
		start := col_ptr[c]
		end := col_ptr[c + 1]
		if start < 0 || end < start || end > nnz {
			return errors.new_literal(err_invalid_structure, .invalid_input, 'non-monotonic csc col_ptr')
		}
		for k := start; k < end; k++ {
			r := row_idx[k]
			if r < 0 || r >= rows {
				return errors.new_literal(err_out_of_bounds, .invalid_input, 'csc row index out of bounds')
			}
			if k > start && row_idx[k - 1] >= r {
				return errors.new_literal(err_invalid_structure, .invalid_input, 'unsorted or duplicate csc row index')
			}
			if nan_policy == .reject && !math.is_finite(values[k]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite csc value under reject policy')
			}
		}
	}
	mut cp := alloc_buf[int](cols + 1)!
	mut ok := false
	defer {
		if !ok {
			cp.destroy()
		}
	}
	for c := 0; c <= cols; c++ {
		cp.set(c, col_ptr[c])!
	}
	if nnz == 0 {
		ok = true
		return Csc{
			n_rows:      rows
			n_cols:      cols
			n_nnz:       0
			col_ptr:     cp
			has_entries: false
			initialized: true
		}
	}
	mut ri := alloc_buf[int](nnz)!
	defer {
		if !ok {
			ri.destroy()
		}
	}
	mut vals := alloc_buf[f64](nnz)!
	defer {
		if !ok {
			vals.destroy()
		}
	}
	for k := 0; k < nnz; k++ {
		ri.set(k, row_idx[k])!
		vals.set(k, values[k])!
	}
	ok = true
	return Csc{
		n_rows:      rows
		n_cols:      cols
		n_nnz:       nnz
		col_ptr:     cp
		row_idx:     ri
		values:      vals
		has_entries: true
		initialized: true
	}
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
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	if row < 0 || row >= m.n_rows || col < 0 || col >= m.n_cols {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'csc index out of bounds')
	}
	if !m.has_entries {
		return 0.0
	}
	start := m.col_ptr.at(col)!
	end := m.col_ptr.at(col + 1)!
	pos := find_sorted_int(&m.row_idx, start, end, row)!
	if pos < 0 {
		return 0.0
	}
	return m.values.at(pos)!
}

// mul_vec_into computes `dst = cfg.alpha * (m * x) + cfg.beta * dst` error-atomically.
// When `cfg.beta == 0.0` (including `-0.0`), overwrites `dst` without reading prior values.
pub fn (m &Csc) mul_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	if x.len != m.n_cols || dst.len != m.n_rows {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'spmv vector length mismatch')
	}
	check_slice_overlap_f64(x, dst, cfg.alias_policy)!
	validate_finite_slice(x, cfg.nan_policy)!
	use_beta := cfg.beta != 0.0
	if use_beta {
		validate_finite_slice(dst, cfg.nan_policy)!
	}
	output_error := 'non-finite csc spmv output under reject policy'
	if !m.has_entries {
		spmv_empty_into(mut dst, cfg, output_error)!
		return
	}
	if cfg.fp_mode == .strict {
		// vlint:allow(mem-into-direct-alloc): Scatter needs private compensated sums per row to retain strict order and reject invalid products before writing dst.
		mut accs := []numeric.Accumulator{cap: m.n_rows}
		defer {
			unsafe { accs.free() }
		}
		for _ in 0 .. m.n_rows {
			accs << numeric.new_accumulator(cfg.nan_policy)!
		}
		for c := 0; c < m.n_cols; c++ {
			xc := x[c]
			start := m.col_ptr.at(c)!
			end := m.col_ptr.at(c + 1)!
			for k := start; k < end; k++ {
				r := m.row_idx.at(k)!
				prod := m.values.at(k)! * xc
				if _ := accs[r].add(prod) {
				} else {
					errors.destroy_error(err)
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite csc spmv product under reject policy')
				}
			}
		}
		spmv_finish_strict(accs, mut dst, cfg, 'non-finite csc spmv sum under reject policy',
			output_error)!
		return
	}
	staged := cfg.nan_policy == .reject || use_beta || f64_slices_overlap(x, dst)
	// vlint:allow(mem-into-direct-alloc): Scatter sums must not overwrite live input or beta operands, or leak partial results on non-finite output.
	mut sums := if staged { []f64{len: m.n_rows} } else { borrow_f64_dst(dst) }
	defer {
		if staged {
			unsafe { sums.free() }
		}
	}
	for r in 0 .. m.n_rows {
		sums[r] = 0.0
	}
	for c := 0; c < m.n_cols; c++ {
		xc := x[c]
		start := m.col_ptr.at(c)!
		end := m.col_ptr.at(c + 1)!
		for k := start; k < end; k++ {
			r := m.row_idx.at(k)!
			sums[r] += m.values.at(k)! * xc
		}
	}
	spmv_finish_approx(mut sums, mut dst, cfg, staged, output_error)!
}

// mul_vec allocates and returns `tensor.Tensor[f64]` holding `cfg.alpha * (m * x)`.
pub fn (m &Csc) mul_vec(x []f64, cfg SpMvConfig) !tensor.Tensor[f64] {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	if x.len != m.n_cols {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'spmv input vector length mismatch')
	}
	mut out := []f64{len: m.n_rows, init: 0.0}
	defer {
		unsafe { out.free() }
	}
	local_cfg := SpMvConfig{
		fp_mode:      cfg.fp_mode
		nan_policy:   cfg.nan_policy
		alias_policy: cfg.alias_policy
		alpha:        cfg.alpha
		beta:         0.0
	}
	m.mul_vec_into(x, mut out, local_cfg)!
	shape_dims := [m.n_rows]
	defer {
		unsafe { shape_dims.free() }
	}
	shape := tensor.new_shape(shape_dims)!
	return tensor.from_slice[f64](out, shape, .row_major)
}

// to_csr converts m into an equivalent canonical Csr matrix.
pub fn (m &Csc) to_csr() !Csr {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	ptr_len := checked_compressed_ptr_len(m.n_rows)!
	mut rp := alloc_buf[int](ptr_len)!
	mut ok := false
	defer {
		if !ok {
			rp.destroy()
		}
	}
	if !m.has_entries || m.n_nnz == 0 {
		ok = true
		return Csr{
			n_rows:      m.n_rows
			n_cols:      m.n_cols
			n_nnz:       0
			row_ptr:     rp
			has_entries: false
			initialized: true
		}
	}
	mut ci := alloc_buf[int](m.n_nnz)!
	defer {
		if !ok {
			ci.destroy()
		}
	}
	mut vals := alloc_buf[f64](m.n_nnz)!
	defer {
		if !ok {
			vals.destroy()
		}
	}
	for k := 0; k < m.n_nnz; k++ {
		r := m.row_idx.at(k)!
		rp.set(r + 1, rp.at(r + 1)! + 1)!
	}
	for r := 0; r < m.n_rows; r++ {
		rp.set(r + 1, rp.at(r + 1)! + rp.at(r)!)!
	}
	mut next := []int{len: m.n_rows, init: 0}
	defer {
		unsafe { next.free() }
	}
	for r := 0; r < m.n_rows; r++ {
		next[r] = rp.at(r)!
	}
	for c := 0; c < m.n_cols; c++ {
		start := m.col_ptr.at(c)!
		end := m.col_ptr.at(c + 1)!
		for k := start; k < end; k++ {
			r := m.row_idx.at(k)!
			pos := next[r]
			next[r] = pos + 1
			ci.set(pos, c)!
			vals.set(pos, m.values.at(k)!)!
		}
	}
	ok = true
	return Csr{
		n_rows:      m.n_rows
		n_cols:      m.n_cols
		n_nnz:       m.n_nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: true
		initialized: true
	}
}

// to_dense materializes m into a dense 2D `tensor.Tensor[f64]`.
pub fn (m &Csc) to_dense(order tensor.MemoryOrder) !tensor.Tensor[f64] {
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csc matrix')
	}
	shape_dims := [m.n_rows, m.n_cols]
	defer {
		unsafe { shape_dims.free() }
	}
	shape := tensor.new_shape(shape_dims)!
	mut t := tensor.zeros[f64](shape, order)!
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	if m.has_entries {
		for c := 0; c < m.n_cols; c++ {
			start := m.col_ptr.at(c)!
			end := m.col_ptr.at(c + 1)!
			for k := start; k < end; k++ {
				t.set_2d(i64(m.row_idx.at(k)!), i64(c), m.values.at(k)!)!
			}
		}
	}
	ok = true
	return t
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
