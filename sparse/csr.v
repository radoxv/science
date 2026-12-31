module sparse

import base.errors
import kernels
import kernels.numeric
import linalg
import math
import memory
import tensor

// Csr is an owned Compressed Sparse Row matrix enforcing monotonic row offsets
// (`row_ptr[0] == 0`, `row_ptr[i] <= row_ptr[i+1]`, `row_ptr[rows] == nnz`) and
// strictly ascending unique column indices within every row.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Csr {
mut:
	n_rows      int
	n_cols      int
	n_nnz       int
	row_ptr     memory.Buffer[int]
	col_idx     memory.Buffer[int]
	values      memory.Buffer[f64]
	has_entries bool
	initialized bool
}

// new_csr constructs a validated Csr matrix from explicit CSR arrays.
// Zero-entry matrices (`nnz == 0`) are valid and do not allocate entry buffers.
pub fn new_csr(rows int, cols int, row_ptr []int, col_idx []int, values []f64, nan_policy kernels.NanPolicy) !Csr {
	if rows <= 0 || cols <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	ptr_len := checked_compressed_ptr_len(rows)!
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if row_ptr.len != ptr_len || col_idx.len != values.len {
		return errors.new_literal(err_invalid_structure, .invalid_input, 'invalid csr array lengths')
	}
	nnz := col_idx.len
	if row_ptr[0] != 0 || row_ptr[rows] != nnz {
		return errors.new_literal(err_invalid_structure, .invalid_input, 'invalid csr row_ptr endpoints')
	}
	for r := 0; r < rows; r++ {
		start := row_ptr[r]
		end := row_ptr[r + 1]
		if start < 0 || end < start || end > nnz {
			return errors.new_literal(err_invalid_structure, .invalid_input, 'non-monotonic csr row_ptr')
		}
		for k := start; k < end; k++ {
			c := col_idx[k]
			if c < 0 || c >= cols {
				return errors.new_literal(err_out_of_bounds, .invalid_input, 'csr column index out of bounds')
			}
			if k > start && col_idx[k - 1] >= c {
				return errors.new_literal(err_invalid_structure, .invalid_input, 'unsorted or duplicate csr column index')
			}
			if nan_policy == .reject && !math.is_finite(values[k]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite csr value under reject policy')
			}
		}
	}
	mut rp := alloc_buf[int](rows + 1)!
	mut ok := false
	defer {
		if !ok {
			rp.destroy()
		}
	}
	for r := 0; r <= rows; r++ {
		rp.set(r, row_ptr[r])!
	}
	if nnz == 0 {
		ok = true
		return Csr{
			n_rows:      rows
			n_cols:      cols
			n_nnz:       0
			row_ptr:     rp
			has_entries: false
			initialized: true
		}
	}
	mut ci := alloc_buf[int](nnz)!
	defer {
		if !ok {
			ci.destroy()
		}
	}
	mut vals := alloc_buf[f64](nnz)!
	defer {
		if !ok {
			vals.destroy()
		}
	}
	for k := 0; k < nnz; k++ {
		ci.set(k, col_idx[k])!
		vals.set(k, values[k])!
	}
	ok = true
	return Csr{
		n_rows:      rows
		n_cols:      cols
		n_nnz:       nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: true
		initialized: true
	}
}

// new_symmetric_tridiagonal_csr builds a square matrix with finite constant
// diagonal and off-diagonal entries, including structurally stored zeros.
pub fn new_symmetric_tridiagonal_csr(n int, diagonal f64, off_diagonal f64) !Csr {
	ptr_len := checked_compressed_ptr_len(n)!
	if u64(n) > (u64(max_int) - 2) / 3 {
		return errors.new_literal(err_overflow, .invalid_input, 'tridiagonal entry count overflows')
	}
	if !math.is_finite(diagonal) || !math.is_finite(off_diagonal) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tridiagonal entry')
	}
	nnz := 3 * n - 2
	mut rp := alloc_buf[int](ptr_len)!
	mut ok := false
	defer {
		if !ok {
			rp.destroy()
		}
	}
	mut ci := alloc_buf[int](nnz)!
	defer {
		if !ok {
			ci.destroy()
		}
	}
	mut values := alloc_buf[f64](nnz)!
	defer {
		if !ok {
			values.destroy()
		}
	}
	mut pos := 0
	for r in 0 .. n {
		rp.set(r, pos)!
		if r > 0 {
			ci.set(pos, r - 1)!
			values.set(pos, off_diagonal)!
			pos++
		}
		ci.set(pos, r)!
		values.set(pos, diagonal)!
		pos++
		if r < n - 1 {
			ci.set(pos, r + 1)!
			values.set(pos, off_diagonal)!
			pos++
		}
	}
	rp.set(n, pos)!
	ok = true
	return Csr{
		n_rows:      n
		n_cols:      n
		n_nnz:       nnz
		row_ptr:     rp
		col_idx:     ci
		values:      values
		has_entries: true
		initialized: true
	}
}

// new_csr_from_dense converts a 2D CPU `tensor.TensorView[f64]` into a Csr matrix,
// dropping entries with `|v| <= drop_tol` (exact zeros when `drop_tol == 0.0`).
pub fn new_csr_from_dense(view tensor.TensorView[f64], drop_tol f64, nan_policy kernels.NanPolicy) !Csr {
	if !view.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if !math.is_finite(drop_tol) || drop_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_tol must be finite and non-negative')
	}
	if !view.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU tensor view unsupported')
	}
	if view.rank() != 2 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'dense view must be rank 2')
	}
	rows := int(view.shape().dim(0)!)
	cols := int(view.shape().dim(1)!)
	if rows <= 0 || cols <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'dense view dimensions must be positive')
	}
	ptr_len := checked_compressed_ptr_len(rows)!
	mut rp := alloc_buf[int](ptr_len)!
	mut ok := false
	defer {
		if !ok {
			rp.destroy()
		}
	}
	mut nnz := 0
	for r := 0; r < rows; r++ {
		mut row_nnz := 0
		for c := 0; c < cols; c++ {
			v := view.at_2d(i64(r), i64(c))!
			if nan_policy == .reject && !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dense entry under reject policy')
			}
			if !(math.abs(v) <= drop_tol) {
				row_nnz++
				nnz++
			}
		}
		rp.set(r + 1, rp.at(r)! + row_nnz)!
	}
	if nnz == 0 {
		ok = true
		return Csr{
			n_rows:      rows
			n_cols:      cols
			n_nnz:       0
			row_ptr:     rp
			has_entries: false
			initialized: true
		}
	}
	mut ci := alloc_buf[int](nnz)!
	defer {
		if !ok {
			ci.destroy()
		}
	}
	mut vals := alloc_buf[f64](nnz)!
	defer {
		if !ok {
			vals.destroy()
		}
	}
	mut pos := 0
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			v := view.at_2d(i64(r), i64(c))!
			if !(math.abs(v) <= drop_tol) {
				ci.set(pos, c)!
				vals.set(pos, v)!
				pos++
			}
		}
	}
	ok = true
	return Csr{
		n_rows:      rows
		n_cols:      cols
		n_nnz:       nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: true
		initialized: true
	}
}

// is_valid reports whether m holds a live initialized Csr matrix.
pub fn (m &Csr) is_valid() bool {
	return m.initialized && m.n_rows > 0 && m.n_cols > 0
}

// rows returns the row count of m (0 if uninitialized).
pub fn (m &Csr) rows() int {
	return if m.is_valid() { m.n_rows } else { 0 }
}

// cols returns the column count of m (0 if uninitialized).
pub fn (m &Csr) cols() int {
	return if m.is_valid() { m.n_cols } else { 0 }
}

// nnz returns the number of stored entries in m (0 if uninitialized).
pub fn (m &Csr) nnz() int {
	return if m.is_valid() { m.n_nnz } else { 0 }
}

// density returns `nnz / (rows * cols)`, or 0.0 when uninitialized.
pub fn (m &Csr) density() f64 {
	if !m.is_valid() {
		return 0.0
	}
	return f64(m.n_nnz) / (f64(m.n_rows) * f64(m.n_cols))
}

// size_bytes returns the byte footprint of the backing CSR buffers (0 if uninitialized).
pub fn (m &Csr) size_bytes() u64 {
	if !m.is_valid() {
		return 0
	}
	return u64(m.n_rows + 1) * u64(sizeof(int)) + u64(m.n_nnz) * (u64(sizeof(int)) + u64(sizeof(f64)))
}

// get returns the entry at `(row, col)` (0.0 when structurally absent) in O(log row_nnz).
pub fn (m &Csr) get(row int, col int) !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if row < 0 || row >= m.n_rows || col < 0 || col >= m.n_cols {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'csr index out of bounds')
	}
	if !m.has_entries {
		return 0.0
	}
	start := m.row_ptr.at(row)!
	end := m.row_ptr.at(row + 1)!
	pos := find_sorted_int(&m.col_idx, start, end, col)!
	if pos < 0 {
		return 0.0
	}
	return m.values.at(pos)!
}

// diagonal_into extracts the main diagonal (length `min(rows, cols)`) into dst atomically.
pub fn (m &Csr) diagonal_into(mut dst []f64) ! {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	diag_len := if m.n_rows < m.n_cols { m.n_rows } else { m.n_cols }
	if dst.len != diag_len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'diagonal destination length mismatch')
	}
	// A constructed matrix is immutable: preflight all fallible reads before publishing.
	for i := 0; i < diag_len; i++ {
		_ = m.get(i, i)!
	}
	for i := 0; i < diag_len; i++ {
		dst[i] = m.get(i, i)!
	}
}

// copy_row_into copies the column indices and values of `row` into `dst_cols` and `dst_vals`,
// returning the number of entries written (error-atomic).
pub fn (m &Csr) copy_row_into(mut dst_cols []int, mut dst_vals []f64, row int) !int {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if row < 0 || row >= m.n_rows {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'csr row index out of bounds')
	}
	start := m.row_ptr.at(row)!
	end := m.row_ptr.at(row + 1)!
	count := end - start
	if dst_cols.len < count || dst_vals.len < count {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'copy_row_into destination buffer too small')
	}
	if !m.has_entries || count == 0 {
		return 0
	}
	for k := 0; k < count; k++ {
		dst_cols[k] = m.col_idx.at(start + k)!
		dst_vals[k] = m.values.at(start + k)!
	}
	return count
}

// mul_vec_into computes `dst = cfg.alpha * (m * x) + cfg.beta * dst` error-atomically.
// When `cfg.beta == 0.0` (including `-0.0`), overwrites `dst` without reading or validating
// prior `dst` values (shape and overlap are still enforced).
pub fn (m &Csr) mul_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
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
	if f64_slices_overlap(x, dst) && m.has_entries {
		// vlint:allow(mem-into-direct-alloc): An earlier destination row can overwrite input needed by a later row; preserve all input until commit.
		mut tmp := []f64{len: m.n_rows}
		defer {
			unsafe { tmp.free() }
		}
		for r in 0 .. m.n_rows {
			tmp[r] = m.spmv_row(x, dst, r, cfg, use_beta)!
		}
		for r in 0 .. m.n_rows {
			dst[r] = tmp[r]
		}
		return
	}
	if cfg.nan_policy == .reject {
		for r in 0 .. m.n_rows {
			_ = m.spmv_row(x, dst, r, cfg, use_beta)!
		}
	}
	for r := 0; r < m.n_rows; r++ {
		dst[r] = m.spmv_row(x, dst, r, cfg, use_beta)!
	}
}

fn (m &Csr) spmv_row(x []f64, dst []f64, r int, cfg SpMvConfig, use_beta bool) !f64 {
	mut row_sum := 0.0
	if m.has_entries {
		start := m.row_ptr.at(r)!
		end := m.row_ptr.at(r + 1)!
		if cfg.fp_mode == .strict {
			mut acc := numeric.new_accumulator(cfg.nan_policy)!
			for k := start; k < end; k++ {
				prod := m.values.at(k)! * x[m.col_idx.at(k)!]
				if _ := acc.add(prod) {
				} else {
					errors.destroy_error(err)
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite spmv product under reject policy')
				}
			}
			row_sum = acc.sum() or {
				errors.destroy_error(err)
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite spmv sum under reject policy')
			}
		} else {
			for k := start; k < end; k++ {
				row_sum += m.values.at(k)! * x[m.col_idx.at(k)!]
			}
		}
	}
	mut out_val := cfg.alpha * row_sum
	if use_beta {
		out_val += cfg.beta * dst[r]
	}
	if cfg.nan_policy == .reject && !math.is_finite(out_val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite spmv output under reject policy')
	}
	return out_val
}

// mul_vec allocates and returns `tensor.Tensor[f64]` holding `cfg.alpha * (m * x)`.
pub fn (m &Csr) mul_vec(x []f64, cfg SpMvConfig) !tensor.Tensor[f64] {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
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

// mul_trans_vec_into computes `dst = cfg.alpha * (m^T * x) + cfg.beta * dst` error-atomically.
// When `cfg.beta == 0.0` (including `-0.0`), overwrites `dst` without reading prior values.
pub fn (m &Csr) mul_trans_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if x.len != m.n_rows || dst.len != m.n_cols {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'spmv transpose vector length mismatch')
	}
	check_slice_overlap_f64(x, dst, cfg.alias_policy)!
	validate_finite_slice(x, cfg.nan_policy)!
	use_beta := cfg.beta != 0.0
	if use_beta {
		validate_finite_slice(dst, cfg.nan_policy)!
	}
	output_error := 'non-finite transpose spmv output under reject policy'
	if !m.has_entries {
		spmv_empty_into(mut dst, cfg, output_error)!
		return
	}
	if cfg.fp_mode == .strict {
		// vlint:allow(mem-into-direct-alloc): Scatter needs private compensated sums per column to retain strict order and reject invalid products before writing dst.
		mut accs := []numeric.Accumulator{cap: m.n_cols}
		defer {
			unsafe { accs.free() }
		}
		for _ in 0 .. m.n_cols {
			accs << numeric.new_accumulator(cfg.nan_policy)!
		}
		for r := 0; r < m.n_rows; r++ {
			xr := x[r]
			start := m.row_ptr.at(r)!
			end := m.row_ptr.at(r + 1)!
			for k := start; k < end; k++ {
				c := m.col_idx.at(k)!
				prod := m.values.at(k)! * xr
				if _ := accs[c].add(prod) {
				} else {
					errors.destroy_error(err)
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite transpose spmv product under reject policy')
				}
			}
		}
		spmv_finish_strict(accs, mut dst, cfg, 'non-finite transpose spmv sum under reject policy',
			output_error)!
		return
	}
	staged := cfg.nan_policy == .reject || use_beta || f64_slices_overlap(x, dst)
	// vlint:allow(mem-into-direct-alloc): Scatter sums must not overwrite live input or beta operands, or leak partial results on non-finite output.
	mut sums := if staged { []f64{len: m.n_cols} } else { borrow_f64_dst(dst) }
	defer {
		if staged {
			unsafe { sums.free() }
		}
	}
	for c in 0 .. m.n_cols {
		sums[c] = 0.0
	}
	for r := 0; r < m.n_rows; r++ {
		xr := x[r]
		start := m.row_ptr.at(r)!
		end := m.row_ptr.at(r + 1)!
		for k := start; k < end; k++ {
			c := m.col_idx.at(k)!
			sums[c] += m.values.at(k)! * xr
		}
	}
	spmv_finish_approx(mut sums, mut dst, cfg, staged, output_error)!
}

// residual_l2 computes the overflow-safe Euclidean residual norm `||b - m * x||_2`.
pub fn (m &Csr) residual_l2(x []f64, b []f64, nan_policy kernels.NanPolicy) !f64 {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if x.len != m.n_cols || b.len != m.n_rows {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'residual vector length mismatch')
	}
	validate_finite_slice(b, nan_policy)!
	mut res := []f64{len: m.n_rows, init: 0.0}
	defer {
		unsafe { res.free() }
	}
	cfg := SpMvConfig{
		fp_mode:      .strict
		nan_policy:   nan_policy
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         0.0
	}
	m.mul_vec_into(x, mut res, cfg)!
	for i := 0; i < m.n_rows; i++ {
		d := b[i] - res[i]
		if nan_policy == .reject && !math.is_finite(d) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite residual entry under reject policy')
		}
		res[i] = d
	}
	if nrm := numeric.norm_l2(res, nan_policy) {
		return nrm
	} else {
		errors.destroy_error(err)
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite residual norm under reject policy')
	}
}

// norm computes the requested matrix norm (`.l1`, `.linf`, or `.frobenius`).
pub fn (m &Csr) norm(kind linalg.NormKind, nan_policy kernels.NanPolicy) !f64 {
	if nan_policy == .unset || kind == .unset || kind == .l2 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid norm kind or nan policy')
	}
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if !m.has_entries || m.n_nnz == 0 {
		return 0.0
	}
	match kind {
		.l1 {
			if !memory.check_array_metadata_cap(m.n_cols, u64(sizeof(f64))) {
				return errors.new_literal(err_overflow, .invalid_input, 'sparse norm workspace size overflow')
			}
			mut col_sums := []f64{len: m.n_cols, init: 0.0}
			defer {
				unsafe { col_sums.free() }
			}
			for k := 0; k < m.n_nnz; k++ {
				v := m.values.at(k)!
				if nan_policy == .reject && !math.is_finite(v) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
				}
				c := m.col_idx.at(k)!
				col_sums[c] += math.abs(v)
			}
			mut max_val := 0.0
			for c := 0; c < m.n_cols; c++ {
				s := col_sums[c]
				if nan_policy == .reject && !math.is_finite(s) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite l1 norm under reject policy')
				}
				if s > max_val || math.is_nan(s) {
					max_val = s
				}
			}
			return max_val
		}
		.linf {
			mut max_val := 0.0
			for r := 0; r < m.n_rows; r++ {
				start := m.row_ptr.at(r)!
				end := m.row_ptr.at(r + 1)!
				mut row_sum := 0.0
				for k := start; k < end; k++ {
					v := m.values.at(k)!
					if nan_policy == .reject && !math.is_finite(v) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
					}
					row_sum += math.abs(v)
				}
				if nan_policy == .reject && !math.is_finite(row_sum) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite linf norm under reject policy')
				}
				if row_sum > max_val || math.is_nan(row_sum) {
					max_val = row_sum
				}
			}
			return max_val
		}
		.frobenius {
			mut scale := 0.0
			mut ssq := 1.0
			mut has_nan := false
			mut has_inf := false
			for k := 0; k < m.n_nnz; k++ {
				v := m.values.at(k)!
				if math.is_nan(v) {
					if nan_policy == .reject {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
					}
					has_nan = true
					continue
				}
				if math.is_inf(v, 0) {
					if nan_policy == .reject {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
					}
					has_inf = true
					continue
				}
				av := math.abs(v)
				if av > 0.0 {
					if scale < av {
						ratio := scale / av
						ssq = 1.0 + ssq * ratio * ratio
						scale = av
					} else {
						ratio := av / scale
						ssq += ratio * ratio
					}
				}
			}
			if has_nan {
				return math.nan()
			}
			if has_inf {
				return math.inf(1)
			}
			res := scale * math.sqrt(ssq)
			if nan_policy == .reject && !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite frobenius norm under reject policy')
			}
			return res
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported norm kind')
		}
	}
}

fn (m &Csr) scatter_columns_into_compressed() !(memory.Buffer[int], memory.Buffer[int], memory.Buffer[f64], bool) {
	ptr_len := checked_compressed_ptr_len(m.n_cols)!
	mut cp := alloc_buf[int](ptr_len)!
	mut ok := false
	defer {
		if !ok {
			cp.destroy()
		}
	}
	if !m.has_entries || m.n_nnz == 0 {
		ok = true
		return cp, memory.Buffer[int]{}, memory.Buffer[f64]{}, false
	}
	mut ri := alloc_buf[int](m.n_nnz)!
	defer {
		if !ok {
			ri.destroy()
		}
	}
	mut vals := alloc_buf[f64](m.n_nnz)!
	defer {
		if !ok {
			vals.destroy()
		}
	}
	for k := 0; k < m.n_nnz; k++ {
		c := m.col_idx.at(k)!
		cp.set(c + 1, cp.at(c + 1)! + 1)!
	}
	for c := 0; c < m.n_cols; c++ {
		cp.set(c + 1, cp.at(c + 1)! + cp.at(c)!)!
	}
	mut next := []int{len: m.n_cols, init: 0}
	defer {
		unsafe { next.free() }
	}
	for c := 0; c < m.n_cols; c++ {
		next[c] = cp.at(c)!
	}
	for r := 0; r < m.n_rows; r++ {
		start := m.row_ptr.at(r)!
		end := m.row_ptr.at(r + 1)!
		for k := start; k < end; k++ {
			c := m.col_idx.at(k)!
			pos := next[c]
			next[c] = pos + 1
			ri.set(pos, r)!
			vals.set(pos, m.values.at(k)!)!
		}
	}
	ok = true
	return cp, ri, vals, true
}

// transpose returns the exact transpose `m^T` in canonical CSR form.
pub fn (m &Csr) transpose() !Csr {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	rp, ci, vals, has_entries := m.scatter_columns_into_compressed()!
	return Csr{
		n_rows:      m.n_cols
		n_cols:      m.n_rows
		n_nnz:       m.n_nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// to_csc converts m into an equivalent canonical Csc matrix.
pub fn (m &Csr) to_csc() !Csc {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	cp, ri, vals, has_entries := m.scatter_columns_into_compressed()!
	return Csc{
		n_rows:      m.n_rows
		n_cols:      m.n_cols
		n_nnz:       m.n_nnz
		col_ptr:     cp
		row_idx:     ri
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// to_coo converts m into a row-major sorted Coo matrix.
pub fn (m &Csr) to_coo() !Coo {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if !m.has_entries || m.n_nnz == 0 {
		return Coo{
			n_rows:      m.n_rows
			n_cols:      m.n_cols
			count:       0
			has_bufs:    false
			initialized: true
		}
	}
	mut rb := alloc_buf[int](m.n_nnz)!
	mut ok := false
	defer {
		if !ok {
			rb.destroy()
		}
	}
	mut cb := alloc_buf[int](m.n_nnz)!
	defer {
		if !ok {
			cb.destroy()
		}
	}
	mut vb := alloc_buf[f64](m.n_nnz)!
	defer {
		if !ok {
			vb.destroy()
		}
	}
	for r := 0; r < m.n_rows; r++ {
		start := m.row_ptr.at(r)!
		end := m.row_ptr.at(r + 1)!
		for k := start; k < end; k++ {
			rb.set(k, r)!
			cb.set(k, m.col_idx.at(k)!)!
			vb.set(k, m.values.at(k)!)!
		}
	}
	ok = true
	return Coo{
		n_rows:      m.n_rows
		n_cols:      m.n_cols
		count:       m.n_nnz
		row_buf:     rb
		col_buf:     cb
		val_buf:     vb
		has_bufs:    true
		initialized: true
	}
}

// to_dense materializes m into a dense 2D `tensor.Tensor[f64]`.
pub fn (m &Csr) to_dense(order tensor.MemoryOrder) !tensor.Tensor[f64] {
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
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
		for r := 0; r < m.n_rows; r++ {
			start := m.row_ptr.at(r)!
			end := m.row_ptr.at(r + 1)!
			for k := start; k < end; k++ {
				t.set_2d(i64(r), i64(m.col_idx.at(k)!), m.values.at(k)!)!
			}
		}
	}
	ok = true
	return t
}

// destroy releases all buffers owned by m idempotently.
pub fn (mut m Csr) destroy() {
	m.row_ptr.destroy()
	if m.has_entries {
		m.col_idx.destroy()
		m.values.destroy()
	}
	m = Csr{}
}
