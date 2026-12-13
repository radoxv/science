module sparse

import base.errors
import base.resources
import kernels
import kernels.numeric
import math
import memory
import tensor

// Coo is an owned Coordinate-list sparse matrix storing explicit `(row, col, val)`
// triplets with declared ordering and duplicate inspection.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Coo {
mut:
	n_rows      int
	n_cols      int
	count       int
	row_buf     memory.Buffer[int]
	col_buf     memory.Buffer[int]
	val_buf     memory.Buffer[f64]
	has_bufs    bool
	initialized bool
}

// new_coo constructs a validated Coo matrix from parallel triplet slices.
pub fn new_coo(rows int, cols int, row_idx []int, col_idx []int, values []f64, nan_policy kernels.NanPolicy) !Coo {
	if rows <= 0 || cols <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if row_idx.len != col_idx.len || row_idx.len != values.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'coo triplet slice lengths must match')
	}
	n := row_idx.len
	for i := 0; i < n; i++ {
		if row_idx[i] < 0 || row_idx[i] >= rows || col_idx[i] < 0 || col_idx[i] >= cols {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'coo entry index out of bounds')
		}
		if nan_policy == .reject && !math.is_finite(values[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite coo entry under reject policy')
		}
	}
	if n == 0 {
		return Coo{
			n_rows:      rows
			n_cols:      cols
			count:       0
			has_bufs:    false
			initialized: true
		}
	}
	mut rb := alloc_buf[int](n)!
	mut ok := false
	defer {
		if !ok {
			rb.destroy()
		}
	}
	mut cb := alloc_buf[int](n)!
	defer {
		if !ok {
			cb.destroy()
		}
	}
	mut vb := alloc_buf[f64](n)!
	defer {
		if !ok {
			vb.destroy()
		}
	}
	for i := 0; i < n; i++ {
		rb.set(i, row_idx[i])!
		cb.set(i, col_idx[i])!
		vb.set(i, values[i])!
	}
	ok = true
	return Coo{
		n_rows:      rows
		n_cols:      cols
		count:       n
		row_buf:     rb
		col_buf:     cb
		val_buf:     vb
		has_bufs:    true
		initialized: true
	}
}

// is_valid reports whether c holds a live initialized Coo matrix.
pub fn (c &Coo) is_valid() bool {
	return c.initialized && c.n_rows > 0 && c.n_cols > 0
}

// rows returns the row dimension of c (0 if uninitialized).
pub fn (c &Coo) rows() int {
	return if c.is_valid() { c.n_rows } else { 0 }
}

// cols returns the column dimension of c (0 if uninitialized).
pub fn (c &Coo) cols() int {
	return if c.is_valid() { c.n_cols } else { 0 }
}

// nnz returns the stored triplet count of c (0 if uninitialized).
pub fn (c &Coo) nnz() int {
	return if c.is_valid() { c.count } else { 0 }
}

// at_entry returns the i-th stored Triplet, failing closed on out-of-bounds or uninitialized c.
pub fn (c &Coo) at_entry(index int) !Triplet {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized coo matrix')
	}
	if index < 0 || index >= c.count || !c.has_bufs {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'coo entry index out of bounds')
	}
	return Triplet{
		row: c.row_buf.at(index)!
		col: c.col_buf.at(index)!
		val: c.val_buf.at(index)!
	}
}

// is_sorted_row_major reports whether c's triplets are in non-decreasing `(row, col)` order.
pub fn (c &Coo) is_sorted_row_major() bool {
	if !c.is_valid() {
		return false
	}
	if c.count <= 1 || !c.has_bufs {
		return true
	}
	for i := 0; i + 1 < c.count; i++ {
		r0 := c.row_buf.at(i) or { return false }
		r1 := c.row_buf.at(i + 1) or { return false }
		if r0 > r1 {
			return false
		}
		if r0 == r1 {
			c0 := c.col_buf.at(i) or { return false }
			c1 := c.col_buf.at(i + 1) or { return false }
			if c0 > c1 {
				return false
			}
		}
	}
	return true
}

fn sort_triplet_order(mut order []int, primary memory.View[int], secondary memory.View[int], n int) ! {
	if n <= 1 {
		return
	}
	mut scratch := []int{len: n}
	defer {
		unsafe { scratch.free() }
	}
	mut width := 1
	for width < n {
		for left := 0; left < n; left += 2 * width {
			mid := if left + width < n { left + width } else { n }
			right := if left + 2 * width < n { left + 2 * width } else { n }
			mut i := left
			mut j := mid
			mut k := left
			for i < mid && j < right {
				ai := order[i]
				aj := order[j]
				pi := primary.at(ai)!
				pj := primary.at(aj)!
				mut take_left := false
				if pi < pj {
					take_left = true
				} else if pi == pj {
					si := secondary.at(ai)!
					sj := secondary.at(aj)!
					if si < sj || (si == sj && ai < aj) {
						take_left = true
					}
				}
				if take_left {
					scratch[k] = ai
					i++
				} else {
					scratch[k] = aj
					j++
				}
				k++
			}
			for i < mid {
				scratch[k] = order[i]
				i++
				k++
			}
			for j < right {
				scratch[k] = order[j]
				j++
				k++
			}
		}
		for idx := 0; idx < n; idx++ {
			order[idx] = scratch[idx]
		}
		width *= 2
	}
}

// has_duplicates reports whether c contains any repeated `(row, col)` coordinates.
pub fn (c &Coo) has_duplicates() bool {
	if !c.is_valid() || c.count <= 1 || !c.has_bufs {
		return false
	}
	if c.is_sorted_row_major() {
		for i := 0; i + 1 < c.count; i++ {
			r0 := c.row_buf.at(i) or { return false }
			r1 := c.row_buf.at(i + 1) or { return false }
			c0 := c.col_buf.at(i) or { return false }
			c1 := c.col_buf.at(i + 1) or { return false }
			if r0 == r1 && c0 == c1 {
				return true
			}
		}
		return false
	}
	mut order := []int{len: c.count, init: index}
	defer {
		unsafe { order.free() }
	}
	rv := c.row_buf.as_view() or { return false }
	cv := c.col_buf.as_view() or { return false }
	sort_triplet_order(mut order, rv, cv, c.count) or { return false }
	for i := 0; i + 1 < c.count; i++ {
		a := order[i]
		b := order[i + 1]
		ra := rv.at(a) or { return false }
		rb := rv.at(b) or { return false }
		ca := cv.at(a) or { return false }
		cb := cv.at(b) or { return false }
		if ra == rb && ca == cb {
			return true
		}
	}
	return false
}

fn validate_norm_policies(dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) ! {
	if dup == .unset || zero_drop == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset normalization policy')
	}
	if !math.is_finite(drop_tol) || drop_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_tol must be finite and non-negative')
	}
	if zero_drop == .drop_below_tol && drop_tol == 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_below_tol requires positive drop_tol')
	}
	if zero_drop != .drop_below_tol && drop_tol != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'drop_tol must be 0.0 unless zero_drop is drop_below_tol')
	}
}

fn normalize_triplets_compressed(major_dim int, minor_dim int, major_view memory.View[int], minor_view memory.View[int], val_view memory.View[f64], count int, dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) !(memory.Buffer[int], memory.Buffer[int], memory.Buffer[f64], int, bool) {
	validate_norm_policies(dup, zero_drop, drop_tol, nan_policy)!
	if major_dim <= 0 || minor_dim <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	mut ptr_buf := alloc_buf[int](major_dim + 1)!
	mut ok := false
	defer {
		if !ok {
			ptr_buf.destroy()
		}
	}
	if count == 0 {
		ok = true
		return ptr_buf, memory.Buffer[int]{}, memory.Buffer[f64]{}, 0, false
	}

	mut order := []int{len: count, init: index}
	defer {
		unsafe { order.free() }
	}
	sort_triplet_order(mut order, major_view, minor_view, count)!

	mut kept_major := []int{cap: count}
	mut kept_minor := []int{cap: count}
	mut kept_vals := []f64{cap: count}
	defer {
		unsafe {
			kept_major.free()
			kept_minor.free()
			kept_vals.free()
		}
	}

	mut idx := 0
	for idx < count {
		first := order[idx]
		maj := major_view.at(first)!
		min := minor_view.at(first)!
		mut end := idx + 1
		for end < count {
			nxt := order[end]
			if major_view.at(nxt)! != maj || minor_view.at(nxt)! != min {
				break
			}
			end++
		}
		group_len := end - idx
		mut agg_val := 0.0
		match dup {
			.reject {
				if group_len > 1 {
					return errors.new_literal(err_duplicate_entry, .conflict, 'duplicate entry under reject policy')
				}
				agg_val = val_view.at(first)!
			}
			.replace {
				agg_val = val_view.at(order[end - 1])!
			}
			.sum {
				if group_len == 1 {
					agg_val = val_view.at(first)!
				} else {
					mut acc := numeric.new_accumulator(nan_policy)!
					for g := idx; g < end; g++ {
						if _ := acc.add(val_view.at(order[g])!) {
						} else {
							code := errors.code_of(err)
							errors.destroy_error(err)
							if code == numeric.err_nan_or_inf {
								return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
							}
							return errors.new_literal(err_overflow, .invalid_input, 'accumulator overflow')
						}
					}
					agg_val = acc.sum() or {
						errors.destroy_error(err)
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
					}
				}
			}
			.unset {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'unset duplicate policy')
			}
		}

		if nan_policy == .reject && !math.is_finite(agg_val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite normalized entry under reject policy')
		}

		mut drop := false
		match zero_drop {
			.keep {}
			.drop_exact_zero {
				if agg_val == 0.0 {
					drop = true
				}
			}
			.drop_below_tol {
				if math.abs(agg_val) <= drop_tol {
					drop = true
				}
			}
			.unset {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'unset zero_drop policy')
			}
		}
		if !drop {
			kept_major << maj
			kept_minor << min
			kept_vals << agg_val
		}
		idx = end
	}

	nnz := kept_vals.len
	if nnz == 0 {
		ok = true
		return ptr_buf, memory.Buffer[int]{}, memory.Buffer[f64]{}, 0, false
	}

	mut minor_buf := alloc_buf[int](nnz)!
	defer {
		if !ok {
			minor_buf.destroy()
		}
	}
	mut val_buf := alloc_buf[f64](nnz)!
	defer {
		if !ok {
			val_buf.destroy()
		}
	}
	for k := 0; k < nnz; k++ {
		maj := kept_major[k]
		ptr_buf.set(maj + 1, ptr_buf.at(maj + 1)! + 1)!
		minor_buf.set(k, kept_minor[k])!
		val_buf.set(k, kept_vals[k])!
	}
	for r := 0; r < major_dim; r++ {
		ptr_buf.set(r + 1, ptr_buf.at(r + 1)! + ptr_buf.at(r)!)!
	}
	ok = true
	return ptr_buf, minor_buf, val_buf, nnz, true
}

// to_csr normalizes c into a canonical sorted-index Csr matrix under explicit policies:
// duplicates are resolved in insertion order first, aggregate finiteness is validated
// under nan_policy, and zero_drop is applied last (including boundary equality `|v| <= drop_tol`).
pub fn (c &Coo) to_csr(dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) !Csr {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized coo matrix')
	}
	validate_norm_policies(dup, zero_drop, drop_tol, nan_policy)!
	if c.count == 0 || !c.has_bufs {
		mut rp := alloc_buf[int](c.n_rows + 1)!
		return Csr{
			n_rows:      c.n_rows
			n_cols:      c.n_cols
			n_nnz:       0
			row_ptr:     rp
			has_entries: false
			initialized: true
		}
	}
	rv := c.row_buf.as_view()!
	cv := c.col_buf.as_view()!
	vv := c.val_buf.as_view()!
	rp, ci, vals, nnz, has_entries := normalize_triplets_compressed(c.n_rows, c.n_cols,
		rv, cv, vv, c.count, dup, zero_drop, drop_tol, nan_policy)!
	return Csr{
		n_rows:      c.n_rows
		n_cols:      c.n_cols
		n_nnz:       nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// to_csc normalizes c into a canonical sorted-index Csc matrix under explicit policies
// (duplicate resolution -> finiteness check -> zero_drop).
pub fn (c &Coo) to_csc(dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) !Csc {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized coo matrix')
	}
	validate_norm_policies(dup, zero_drop, drop_tol, nan_policy)!
	if c.count == 0 || !c.has_bufs {
		mut cp := alloc_buf[int](c.n_cols + 1)!
		return Csc{
			n_rows:      c.n_rows
			n_cols:      c.n_cols
			n_nnz:       0
			col_ptr:     cp
			has_entries: false
			initialized: true
		}
	}
	rv := c.row_buf.as_view()!
	cv := c.col_buf.as_view()!
	vv := c.val_buf.as_view()!
	cp, ri, vals, nnz, has_entries := normalize_triplets_compressed(c.n_cols, c.n_rows,
		cv, rv, vv, c.count, dup, zero_drop, drop_tol, nan_policy)!
	return Csc{
		n_rows:      c.n_rows
		n_cols:      c.n_cols
		n_nnz:       nnz
		col_ptr:     cp
		row_idx:     ri
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// to_dense materializes c into a dense `tensor.Tensor[f64]` under explicit `dup` policy and `order`.
pub fn (c &Coo) to_dense(dup DuplicatePolicy, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	if dup == .unset || order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset duplicate or memory order policy')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized coo matrix')
	}
	mut csr := c.to_csr(dup, .keep, 0.0, .propagate)!
	defer {
		csr.destroy()
	}
	return csr.to_dense(order)
}

// destroy releases all buffers owned by c idempotently.
pub fn (mut c Coo) destroy() {
	if c.has_bufs {
		c.row_buf.destroy()
		c.col_buf.destroy()
		c.val_buf.destroy()
	}
	c = Coo{}
}

// SparseBuilder is a bounded, error-atomic triplet staging container that
// normalizes entries into `Coo`, `Csr`, or `Csc`.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct SparseBuilder {
mut:
	cfg         BuilderConfig
	count       int
	row_buf     memory.Buffer[int]
	col_buf     memory.Buffer[int]
	val_buf     memory.Buffer[f64]
	initialized bool
}

// new_sparse_builder constructs a bounded SparseBuilder from validated cfg.
pub fn new_sparse_builder(cfg BuilderConfig) !SparseBuilder {
	cfg.validate()!
	mut rb := alloc_buf[int](cfg.max_entries)!
	mut ok := false
	defer {
		if !ok {
			rb.destroy()
		}
	}
	mut cb := alloc_buf[int](cfg.max_entries)!
	defer {
		if !ok {
			cb.destroy()
		}
	}
	mut vb := alloc_buf[f64](cfg.max_entries)!
	defer {
		if !ok {
			vb.destroy()
		}
	}
	ok = true
	return SparseBuilder{
		cfg:         cfg
		count:       0
		row_buf:     rb
		col_buf:     cb
		val_buf:     vb
		initialized: true
	}
}

// new_sparse_builder_with_budget constructs a SparseBuilder reserving its backing storage from budget.
pub fn new_sparse_builder_with_budget(cfg BuilderConfig, mut budget resources.Budget) !SparseBuilder {
	cfg.validate()!
	mut rb := alloc_buf_with_budget[int](cfg.max_entries, mut budget)!
	mut ok := false
	defer {
		if !ok {
			rb.destroy()
		}
	}
	mut cb := alloc_buf_with_budget[int](cfg.max_entries, mut budget)!
	defer {
		if !ok {
			cb.destroy()
		}
	}
	mut vb := alloc_buf_with_budget[f64](cfg.max_entries, mut budget)!
	defer {
		if !ok {
			vb.destroy()
		}
	}
	ok = true
	return SparseBuilder{
		cfg:         cfg
		count:       0
		row_buf:     rb
		col_buf:     cb
		val_buf:     vb
		initialized: true
	}
}

// is_valid reports whether b holds an initialized SparseBuilder.
pub fn (b &SparseBuilder) is_valid() bool {
	return b.initialized && b.cfg.max_entries > 0
}

// rows returns the configured row count (0 if uninitialized).
pub fn (b &SparseBuilder) rows() int {
	return if b.is_valid() { b.cfg.rows } else { 0 }
}

// cols returns the configured column count (0 if uninitialized).
pub fn (b &SparseBuilder) cols() int {
	return if b.is_valid() { b.cfg.cols } else { 0 }
}

// len returns the number of staged triplets (0 if uninitialized).
pub fn (b &SparseBuilder) len() int {
	return if b.is_valid() { b.count } else { 0 }
}

// cap returns the maximum staged triplet capacity (0 if uninitialized).
pub fn (b &SparseBuilder) cap() int {
	return if b.is_valid() { b.cfg.max_entries } else { 0 }
}

// add appends one validated triplet `(row, col, val)` atomically.
pub fn (mut b SparseBuilder) add(row int, col int, val f64) ! {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse builder')
	}
	if row < 0 || row >= b.cfg.rows || col < 0 || col >= b.cfg.cols {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'sparse builder entry out of bounds')
	}
	if b.cfg.nan_policy == .reject && !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
	}
	if b.count >= b.cfg.max_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sparse builder capacity exceeded')
	}
	b.row_buf.set(b.count, row)!
	b.col_buf.set(b.count, col)!
	b.val_buf.set(b.count, val)!
	b.count++
}

// add_triplets validates all entries before appending them atomically.
pub fn (mut b SparseBuilder) add_triplets(entries []Triplet) ! {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse builder')
	}
	if entries.len > b.cfg.max_entries - b.count {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sparse builder capacity exceeded')
	}
	for e in entries {
		if e.row < 0 || e.row >= b.cfg.rows || e.col < 0 || e.col >= b.cfg.cols {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'sparse builder entry out of bounds')
		}
		if b.cfg.nan_policy == .reject && !math.is_finite(e.val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry under reject policy')
		}
	}
	for e in entries {
		b.row_buf.set(b.count, e.row)!
		b.col_buf.set(b.count, e.col)!
		b.val_buf.set(b.count, e.val)!
		b.count++
	}
}

// clear removes all staged triplets while retaining allocated capacity.
pub fn (mut b SparseBuilder) clear() {
	if b.is_valid() {
		b.count = 0
	}
}

// build_coo snapshots staged triplets into an owned Coo matrix without mutating b.
pub fn (b &SparseBuilder) build_coo() !Coo {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse builder')
	}
	if b.count == 0 {
		return Coo{
			n_rows:      b.cfg.rows
			n_cols:      b.cfg.cols
			count:       0
			has_bufs:    false
			initialized: true
		}
	}
	mut rb := alloc_buf[int](b.count)!
	mut ok := false
	defer {
		if !ok {
			rb.destroy()
		}
	}
	mut cb := alloc_buf[int](b.count)!
	defer {
		if !ok {
			cb.destroy()
		}
	}
	mut vb := alloc_buf[f64](b.count)!
	defer {
		if !ok {
			vb.destroy()
		}
	}
	for i := 0; i < b.count; i++ {
		rb.set(i, b.row_buf.at(i)!)!
		cb.set(i, b.col_buf.at(i)!)!
		vb.set(i, b.val_buf.at(i)!)!
	}
	ok = true
	return Coo{
		n_rows:      b.cfg.rows
		n_cols:      b.cfg.cols
		count:       b.count
		row_buf:     rb
		col_buf:     cb
		val_buf:     vb
		has_bufs:    true
		initialized: true
	}
}

// build_csr normalizes staged triplets into an owned Csr matrix without mutating b
// (duplicate resolution -> finiteness validation -> zero_drop).
pub fn (b &SparseBuilder) build_csr() !Csr {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse builder')
	}
	if b.count == 0 {
		mut rp := alloc_buf[int](b.cfg.rows + 1)!
		return Csr{
			n_rows:      b.cfg.rows
			n_cols:      b.cfg.cols
			n_nnz:       0
			row_ptr:     rp
			has_entries: false
			initialized: true
		}
	}
	rv := b.row_buf.view(0, b.count)!
	cv := b.col_buf.view(0, b.count)!
	vv := b.val_buf.view(0, b.count)!
	rp, ci, vals, nnz, has_entries := normalize_triplets_compressed(b.cfg.rows, b.cfg.cols,
		rv, cv, vv, b.count, b.cfg.duplicate_policy, b.cfg.zero_drop, b.cfg.drop_tol,
		b.cfg.nan_policy)!
	return Csr{
		n_rows:      b.cfg.rows
		n_cols:      b.cfg.cols
		n_nnz:       nnz
		row_ptr:     rp
		col_idx:     ci
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// build_csc normalizes staged triplets into an owned Csc matrix without mutating b
// (duplicate resolution -> finiteness validation -> zero_drop).
pub fn (b &SparseBuilder) build_csc() !Csc {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse builder')
	}
	if b.count == 0 {
		mut cp := alloc_buf[int](b.cfg.cols + 1)!
		return Csc{
			n_rows:      b.cfg.rows
			n_cols:      b.cfg.cols
			n_nnz:       0
			col_ptr:     cp
			has_entries: false
			initialized: true
		}
	}
	rv := b.row_buf.view(0, b.count)!
	cv := b.col_buf.view(0, b.count)!
	vv := b.val_buf.view(0, b.count)!
	cp, ri, vals, nnz, has_entries := normalize_triplets_compressed(b.cfg.cols, b.cfg.rows,
		cv, rv, vv, b.count, b.cfg.duplicate_policy, b.cfg.zero_drop, b.cfg.drop_tol,
		b.cfg.nan_policy)!
	return Csc{
		n_rows:      b.cfg.rows
		n_cols:      b.cfg.cols
		n_nnz:       nnz
		col_ptr:     cp
		row_idx:     ri
		values:      vals
		has_entries: has_entries
		initialized: true
	}
}

// destroy releases all buffers owned by b idempotently.
pub fn (mut b SparseBuilder) destroy() {
	b.row_buf.destroy()
	b.col_buf.destroy()
	b.val_buf.destroy()
	b = SparseBuilder{}
}
