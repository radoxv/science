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
		r0 := c.row_buf.at(i) or {
			errors.destroy_error(err)
			return false
		}
		r1 := c.row_buf.at(i + 1) or {
			errors.destroy_error(err)
			return false
		}
		if r0 > r1 {
			return false
		}
		if r0 == r1 {
			c0 := c.col_buf.at(i) or {
				errors.destroy_error(err)
				return false
			}
			c1 := c.col_buf.at(i + 1) or {
				errors.destroy_error(err)
				return false
			}
			if c0 > c1 {
				return false
			}
		}
	}
	return true
}

const row_insertion_sort_threshold = 32

fn sort_row_ints(mut cols []int, start int, deg int, mut scratch []int) {
	if deg <= 1 {
		return
	}
	if deg <= row_insertion_sort_threshold {
		for i := start + 1; i < start + deg; i++ {
			k := cols[i]
			mut j := i
			for j > start && cols[j - 1] > k {
				cols[j] = cols[j - 1]
				j--
			}
			cols[j] = k
		}
		return
	}
	mut already_sorted := true
	for i := start + 1; i < start + deg; i++ {
		if cols[i - 1] > cols[i] {
			already_sorted = false
			break
		}
	}
	if already_sorted {
		return
	}
	run_size := 16
	for base := 0; base < deg; base += run_size {
		rem := deg - base
		rlen := if run_size < rem { run_size } else { rem }
		lo := start + base
		hi := lo + rlen
		for i := lo + 1; i < hi; i++ {
			k := cols[i]
			mut j := i
			for j > lo && cols[j - 1] > k {
				cols[j] = cols[j - 1]
				j--
			}
			cols[j] = k
		}
	}
	mut width := run_size
	for width < deg {
		mut left := 0
		for left < deg {
			rem := deg - left
			if rem <= width {
				for k := left; k < deg; k++ {
					scratch[k] = cols[start + k]
				}
				break
			}
			mid := left + width
			rem_after_mid := deg - mid
			right := mid + if width < rem_after_mid { width } else { rem_after_mid }
			mut i := left
			mut j := mid
			mut k := left
			for i < mid && j < right {
				if cols[start + i] <= cols[start + j] {
					scratch[k] = cols[start + i]
					i++
				} else {
					scratch[k] = cols[start + j]
					j++
				}
				k++
			}
			for i < mid {
				scratch[k] = cols[start + i]
				i++
				k++
			}
			for j < right {
				scratch[k] = cols[start + j]
				j++
				k++
			}
			if right == deg {
				break
			}
			left = right
		}
		for k := 0; k < deg; k++ {
			cols[start + k] = scratch[k]
		}
		if width > deg / 2 {
			break
		}
		width *= 2
	}
}

fn sort_row_pairs_stable(mut minors []int, mut vals []f64, start int, deg int, mut scratch_min []int, mut scratch_val []f64) {
	if deg <= 1 {
		return
	}
	if deg <= row_insertion_sort_threshold {
		for i := start + 1; i < start + deg; i++ {
			km := minors[i]
			kv := vals[i]
			mut j := i
			for j > start && minors[j - 1] > km {
				minors[j] = minors[j - 1]
				vals[j] = vals[j - 1]
				j--
			}
			minors[j] = km
			vals[j] = kv
		}
		return
	}
	mut already_sorted := true
	for i := start + 1; i < start + deg; i++ {
		if minors[i - 1] > minors[i] {
			already_sorted = false
			break
		}
	}
	if already_sorted {
		return
	}
	run_size := 16
	for base := 0; base < deg; base += run_size {
		rem := deg - base
		rlen := if run_size < rem { run_size } else { rem }
		lo := start + base
		hi := lo + rlen
		for i := lo + 1; i < hi; i++ {
			km := minors[i]
			kv := vals[i]
			mut j := i
			for j > lo && minors[j - 1] > km {
				minors[j] = minors[j - 1]
				vals[j] = vals[j - 1]
				j--
			}
			minors[j] = km
			vals[j] = kv
		}
	}
	mut width := run_size
	mut in_scratch := false
	for width < deg {
		mut left := 0
		if !in_scratch {
			for left < deg {
				rem := deg - left
				if rem <= width {
					for k := left; k < deg; k++ {
						scratch_min[k] = minors[start + k]
						scratch_val[k] = vals[start + k]
					}
					break
				}
				mid := left + width
				rem_after_mid := deg - mid
				right := mid + if width < rem_after_mid { width } else { rem_after_mid }
				mut i := left
				mut j := mid
				mut k := left
				for i < mid && j < right {
					if minors[start + i] <= minors[start + j] {
						scratch_min[k] = minors[start + i]
						scratch_val[k] = vals[start + i]
						i++
					} else {
						scratch_min[k] = minors[start + j]
						scratch_val[k] = vals[start + j]
						j++
					}
					k++
				}
				for i < mid {
					scratch_min[k] = minors[start + i]
					scratch_val[k] = vals[start + i]
					i++
					k++
				}
				for j < right {
					scratch_min[k] = minors[start + j]
					scratch_val[k] = vals[start + j]
					j++
					k++
				}
				if right == deg {
					break
				}
				left = right
			}
		} else {
			for left < deg {
				rem := deg - left
				if rem <= width {
					for k := left; k < deg; k++ {
						minors[start + k] = scratch_min[k]
						vals[start + k] = scratch_val[k]
					}
					break
				}
				mid := left + width
				rem_after_mid := deg - mid
				right := mid + if width < rem_after_mid { width } else { rem_after_mid }
				mut i := left
				mut j := mid
				mut k := left
				for i < mid && j < right {
					if scratch_min[i] <= scratch_min[j] {
						minors[start + k] = scratch_min[i]
						vals[start + k] = scratch_val[i]
						i++
					} else {
						minors[start + k] = scratch_min[j]
						vals[start + k] = scratch_val[j]
						j++
					}
					k++
				}
				for i < mid {
					minors[start + k] = scratch_min[i]
					vals[start + k] = scratch_val[i]
					i++
					k++
				}
				for j < right {
					minors[start + k] = scratch_min[j]
					vals[start + k] = scratch_val[j]
					j++
					k++
				}
				if right == deg {
					break
				}
				left = right
			}
		}
		in_scratch = !in_scratch
		if width > deg / 2 {
			break
		}
		width *= 2
	}
	if in_scratch {
		for k := 0; k < deg; k++ {
			minors[start + k] = scratch_min[k]
			vals[start + k] = scratch_val[k]
		}
	}
}

fn has_duplicates_by_sort(rv memory.View[int], cv memory.View[int], n int) bool {
	mut order := []int{len: n, init: index}
	mut scratch := []int{len: n, init: 0}
	defer {
		unsafe {
			order.free()
			scratch.free()
		}
	}
	mut width := 1
	for width < n {
		mut left := 0
		for left < n {
			rem := n - left
			if rem <= width {
				for k := left; k < n; k++ {
					scratch[k] = order[k]
				}
				break
			}
			mid := left + width
			rem_after_mid := n - mid
			right := mid + if width < rem_after_mid { width } else { rem_after_mid }
			mut i := left
			mut j := mid
			mut k := left
			for i < mid && j < right {
				ai := order[i]
				aj := order[j]
				ri := rv.at(ai) or {
					errors.destroy_error(err)
					return false
				}
				rj := rv.at(aj) or {
					errors.destroy_error(err)
					return false
				}
				mut take_left := false
				if ri < rj {
					take_left = true
				} else if ri == rj {
					ci := cv.at(ai) or {
						errors.destroy_error(err)
						return false
					}
					cj := cv.at(aj) or {
						errors.destroy_error(err)
						return false
					}
					if ci <= cj {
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
			if right == n {
				break
			}
			left = right
		}
		for idx := 0; idx < n; idx++ {
			order[idx] = scratch[idx]
		}
		if width > n / 2 {
			break
		}
		width *= 2
	}
	for i := 0; i + 1 < n; i++ {
		a := order[i]
		b := order[i + 1]
		ra := rv.at(a) or {
			errors.destroy_error(err)
			return false
		}
		rb := rv.at(b) or {
			errors.destroy_error(err)
			return false
		}
		ca := cv.at(a) or {
			errors.destroy_error(err)
			return false
		}
		cb := cv.at(b) or {
			errors.destroy_error(err)
			return false
		}
		if ra == rb && ca == cb {
			return true
		}
	}
	return false
}

// has_duplicates reports whether c contains any repeated `(row, col)` coordinates.
// Uses `O(rows + nnz + sum(d_i log d_i))` row-degree counting when `rows <= nnz`
// (and `rows < max_int`), falling back to `O(nnz log nnz)` / `O(nnz)`-space
// index sorting for hypersparse shapes so memory stays bounded by `O(nnz)`.
pub fn (c &Coo) has_duplicates() bool {
	if !c.is_valid() || c.count <= 1 || !c.has_bufs {
		return false
	}
	if c.is_sorted_row_major() {
		for i := 0; i + 1 < c.count; i++ {
			r0 := c.row_buf.at(i) or {
				errors.destroy_error(err)
				return false
			}
			r1 := c.row_buf.at(i + 1) or {
				errors.destroy_error(err)
				return false
			}
			c0 := c.col_buf.at(i) or {
				errors.destroy_error(err)
				return false
			}
			c1 := c.col_buf.at(i + 1) or {
				errors.destroy_error(err)
				return false
			}
			if r0 == r1 && c0 == c1 {
				return true
			}
		}
		return false
	}
	rv := c.row_buf.as_view() or {
		errors.destroy_error(err)
		return false
	}
	cv := c.col_buf.as_view() or {
		errors.destroy_error(err)
		return false
	}
	if c.n_rows == max_int || c.n_rows > c.count {
		return has_duplicates_by_sort(rv, cv, c.count)
	}
	mut counts := []int{len: c.n_rows + 1, init: 0}
	defer {
		unsafe { counts.free() }
	}
	for i := 0; i < c.count; i++ {
		r := rv.at(i) or {
			errors.destroy_error(err)
			return false
		}
		if r < 0 || r >= c.n_rows {
			return false
		}
		counts[r + 1]++
	}
	mut max_deg := 0
	for r := 0; r < c.n_rows; r++ {
		deg := counts[r + 1]
		if deg > max_deg {
			max_deg = deg
		}
		counts[r + 1] += counts[r]
	}
	if max_deg <= 1 {
		return false
	}
	mut write_pos := []int{len: c.n_rows, init: 0}
	mut scat_col := []int{len: c.count, init: 0}
	scratch_len := if max_deg > row_insertion_sort_threshold { max_deg } else { 0 }
	mut scratch := []int{len: scratch_len, init: 0}
	defer {
		unsafe {
			write_pos.free()
			scat_col.free()
			if scratch.cap > 0 {
				scratch.free()
			}
		}
	}
	for r := 0; r < c.n_rows; r++ {
		write_pos[r] = counts[r]
	}
	for i := 0; i < c.count; i++ {
		r := rv.at(i) or {
			errors.destroy_error(err)
			return false
		}
		col := cv.at(i) or {
			errors.destroy_error(err)
			return false
		}
		pos := write_pos[r]
		scat_col[pos] = col
		write_pos[r] = pos + 1
	}
	for r := 0; r < c.n_rows; r++ {
		start := counts[r]
		end := counts[r + 1]
		deg := end - start
		if deg <= 1 {
			continue
		}
		sort_row_ints(mut scat_col, start, deg, mut scratch)
		for i := start; i + 1 < end; i++ {
			if scat_col[i] == scat_col[i + 1] {
				return true
			}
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

// normalize_triplets_compressed converts coordinate triplets into sorted CSR/CSC
// buffers in `O(major_dim + nnz + sum(d_i log d_i))` time via degree counting,
// prefix sum, stable insertion-order scatter, and per-row/column stable sort.
fn normalize_triplets_compressed(major_dim int, minor_dim int, major_view memory.View[int], minor_view memory.View[int], val_view memory.View[f64], count int, dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) !(memory.Buffer[int], memory.Buffer[int], memory.Buffer[f64], int, bool) {
	validate_norm_policies(dup, zero_drop, drop_tol, nan_policy)!
	if major_dim <= 0 || minor_dim <= 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'sparse matrix dimensions must be positive')
	}
	ptr_len := checked_compressed_ptr_len(major_dim)!
	mut ptr_buf := alloc_buf[int](ptr_len)!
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

	mut counts := []int{len: major_dim + 1, init: 0}
	defer {
		unsafe { counts.free() }
	}
	for i := 0; i < count; i++ {
		maj := major_view.at(i)!
		if maj < 0 || maj >= major_dim {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'sparse major index out of bounds')
		}
		counts[maj + 1]++
	}
	mut max_deg := 0
	for r := 0; r < major_dim; r++ {
		deg := counts[r + 1]
		if deg > max_deg {
			max_deg = deg
		}
		counts[r + 1] += counts[r]
	}

	mut write_pos := []int{len: major_dim, init: 0}
	mut scat_minor := []int{len: count, init: 0}
	mut scat_val := []f64{len: count, init: 0.0}
	scratch_len := if max_deg > row_insertion_sort_threshold { max_deg } else { 0 }
	mut scratch_minor := []int{len: scratch_len, init: 0}
	mut scratch_val := []f64{len: scratch_len, init: 0.0}
	defer {
		unsafe {
			write_pos.free()
			scat_minor.free()
			scat_val.free()
			if scratch_minor.cap > 0 {
				scratch_minor.free()
			}
			if scratch_val.cap > 0 {
				scratch_val.free()
			}
		}
	}
	for r := 0; r < major_dim; r++ {
		write_pos[r] = counts[r]
	}
	// Scatter in ascending insertion index so equal-(major, minor) entries arrive
	// in exact original order; per-row stable sort preserves that order.
	for i := 0; i < count; i++ {
		maj := major_view.at(i)!
		min := minor_view.at(i)!
		if min < 0 || min >= minor_dim {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'sparse minor index out of bounds')
		}
		pos := write_pos[maj]
		scat_minor[pos] = min
		scat_val[pos] = val_view.at(i)!
		write_pos[maj] = pos + 1
	}

	mut out_nnz := 0
	ptr_buf.set(0, 0)!
	for r := 0; r < major_dim; r++ {
		row_start := counts[r]
		row_end := counts[r + 1]
		deg := row_end - row_start
		if deg > 1 {
			sort_row_pairs_stable(mut scat_minor, mut scat_val, row_start, deg, mut scratch_minor, mut
				scratch_val)
		}
		mut idx := row_start
		for idx < row_end {
			min := scat_minor[idx]
			mut end := idx + 1
			for end < row_end && scat_minor[end] == min {
				end++
			}
			group_len := end - idx
			mut agg_val := 0.0
			match dup {
				.reject {
					if group_len > 1 {
						return errors.new_literal(err_duplicate_entry, .conflict, 'duplicate entry under reject policy')
					}
					agg_val = scat_val[idx]
				}
				.replace {
					agg_val = scat_val[end - 1]
				}
				.sum {
					if group_len == 1 {
						agg_val = scat_val[idx]
					} else {
						mut acc := numeric.new_accumulator(nan_policy)!
						for g := idx; g < end; g++ {
							if _ := acc.add(scat_val[g]) {
							} else {
								code := errors.code_of(err)
								errors.destroy_error(err)
								if code == numeric.err_nan_or_inf {
									return errors.new_literal(err_nan_or_inf, .invalid_input,
										'non-finite sum under reject policy')
								}
								return errors.new_literal(err_overflow, .invalid_input,
									'accumulator overflow')
							}
						}
						agg_val = acc.sum() or {
							errors.destroy_error(err)
							return errors.new_literal(err_nan_or_inf, .invalid_input,
								'non-finite sum under reject policy')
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
				// Invariant: out_nnz <= idx because each consumed group of >= 1
				// entry emits at most 1 compacted entry.
				scat_minor[out_nnz] = min
				scat_val[out_nnz] = agg_val
				out_nnz++
			}
			idx = end
		}
		ptr_buf.set(r + 1, out_nnz)!
	}

	if out_nnz == 0 {
		ok = true
		return ptr_buf, memory.Buffer[int]{}, memory.Buffer[f64]{}, 0, false
	}

	mut minor_buf := alloc_buf[int](out_nnz)!
	defer {
		if !ok {
			minor_buf.destroy()
		}
	}
	mut val_buf := alloc_buf[f64](out_nnz)!
	defer {
		if !ok {
			val_buf.destroy()
		}
	}
	for k := 0; k < out_nnz; k++ {
		minor_buf.set(k, scat_minor[k])!
		val_buf.set(k, scat_val[k])!
	}
	ok = true
	return ptr_buf, minor_buf, val_buf, out_nnz, true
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
		ptr_len := checked_compressed_ptr_len(c.n_rows)!
		mut rp := alloc_buf[int](ptr_len)!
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
		ptr_len := checked_compressed_ptr_len(c.n_cols)!
		mut cp := alloc_buf[int](ptr_len)!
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
		ptr_len := checked_compressed_ptr_len(b.cfg.rows)!
		mut rp := alloc_buf[int](ptr_len)!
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
		ptr_len := checked_compressed_ptr_len(b.cfg.cols)!
		mut cp := alloc_buf[int](ptr_len)!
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
