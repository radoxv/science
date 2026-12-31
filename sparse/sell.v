module sparse

import base.errors
import kernels.numeric
import math
import memory
import tensor

// max_sell_slice_height is the explicit upper bound on `SellConfig.slice_height` (`C`).
pub const max_sell_slice_height = 64

// SellConfig configures slice height `C` (rows packed column-major per SELL slice)
// and local sorting window `sigma` (consecutive rows stably sorted by descending row
// length to bound padding overhead; `sort_window == 1` preserves original row order).
// Zero value fails closed.
pub struct SellConfig {
pub:
	slice_height int
	sort_window  int
}

// validate verifies that `slice_height` is in `[1, max_sell_slice_height]` and
// `sort_window >= 1`.
pub fn (c SellConfig) validate() ! {
	if c.slice_height <= 0 || c.sort_window <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'sell slice_height and sort_window must be positive')
	}
	if c.slice_height > max_sell_slice_height {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'sell slice_height exceeds max_sell_slice_height')
	}
}

// strict_sell_config returns a validated SellConfig for the requested slice height `C`
// and local sorting window `sigma`.
pub fn strict_sell_config(slice_height int, sort_window int) !SellConfig {
	cfg := SellConfig{
		slice_height: slice_height
		sort_window:  sort_window
	}
	cfg.validate()!
	return cfg
}

struct SellRowKey {
	len int
	row int
}

fn compare_sell_row_key(a &SellRowKey, b &SellRowKey) int {
	if a.len > b.len {
		return -1
	}
	if a.len < b.len {
		return 1
	}
	if a.row < b.row {
		return -1
	}
	if a.row > b.row {
		return 1
	}
	return 0
}

// SellMatrix is an owned SELL-C-sigma sparse matrix storing slices of `C` rows in
// column-major order with compact 32-bit column indices (`i32`) and optional local
// row-length permutation across windows of `sigma` rows.
// Intra-row ascending column order is strictly preserved and padding slots are never
// multiplied by `x`, yielding bit-exact SpMV parity with `Csr.mul_vec_into` across
// both `.strict` and `.approx` modes and both `.reject` and `.propagate` NaN policies.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct SellMatrix {
mut:
	n_rows         int
	n_cols         int
	n_nnz          int
	c_height       int
	sigma          int
	n_slices       int
	total_slots    int
	has_perm       bool
	has_entries    bool
	has_non_finite bool
	slice_ptr      memory.Buffer[int]
	slice_min_len  memory.Buffer[int]
	slice_max_len  memory.Buffer[int]
	row_len        memory.Buffer[int]
	perm           memory.Buffer[int]
	inv_perm       memory.Buffer[int]
	col_idx        memory.Buffer[i32]
	values         memory.Buffer[f64]
	initialized    bool
}

fn checked_sell_slice_dims(n_rows int, c_height int) !(int, int) {
	num := memory.checked_add_u64(u64(n_rows), u64(c_height - 1)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'sell slice count overflow')
	}
	n_slices_u64 := num / u64(c_height)
	padded_u64 := memory.checked_mul_u64(n_slices_u64, u64(c_height)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'sell padded row count overflow')
	}
	if n_slices_u64 > u64(max_int - 1) || padded_u64 > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'sell slice dimensions overflow')
	}
	return int(n_slices_u64), int(padded_u64)
}

// new_sell_from_csr converts a validated `Csr` matrix into an owned `SellMatrix`
// with explicit `SellConfig` (`C`, `sigma`) without mutating `src`.
// Zero-entry matrices (`nnz == 0`) are valid and do not allocate entry buffers.
pub fn new_sell_from_csr(src &Csr, cfg SellConfig) !SellMatrix {
	cfg.validate()!
	if !src.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if u64(src.n_cols) > u64(max_i32) {
		return errors.new_literal(err_overflow, .invalid_input, 'csr column count exceeds i32 sell index range')
	}
	n_rows := src.n_rows
	n_cols := src.n_cols
	n_nnz := src.n_nnz
	c_h := cfg.slice_height
	sigma := cfg.sort_window
	n_slices, padded_rows := checked_sell_slice_dims(n_rows, c_h)!
	has_perm := sigma > 1 && n_rows > 1

	mut m := SellMatrix{
		n_rows:      n_rows
		n_cols:      n_cols
		n_nnz:       n_nnz
		c_height:    c_h
		sigma:       sigma
		n_slices:    n_slices
		has_perm:    has_perm
		initialized: true
	}
	mut ok := false
	defer {
		if !ok {
			m.destroy()
		}
	}
	m.slice_ptr = alloc_buf[int](n_slices + 1)!
	m.slice_min_len = alloc_buf[int](n_slices)!
	m.slice_max_len = alloc_buf[int](n_slices)!
	m.row_len = alloc_buf[int](padded_rows)!

	src_rp_v := src.row_ptr.as_view()!
	src_rp := unsafe { &int(src_rp_v.raw_ptr()) }

	if has_perm {
		m.perm = alloc_buf[int](n_rows)!
		m.inv_perm = alloc_buf[int](n_rows)!
		mut perm_mv := m.perm.as_mut_view()!
		mut inv_mv := m.inv_perm.as_mut_view()!
		mut pp := unsafe { &int(perm_mv.raw_mut_ptr()) }
		mut ip := unsafe { &int(inv_mv.raw_mut_ptr()) }
		win_cap := if sigma < n_rows { sigma } else { n_rows }
		mut win := []SellRowKey{cap: win_cap}
		defer {
			unsafe { win.free() }
		}
		for w_start := 0; w_start < n_rows; w_start += sigma {
			mut w_end := w_start + sigma
			if w_end > n_rows {
				w_end = n_rows
			}
			win.clear()
			for r := w_start; r < w_end; r++ {
				rl := unsafe { src_rp[r + 1] - src_rp[r] }
				win << SellRowKey{
					len: rl
					row: r
				}
			}
			win.sort_with_compare(compare_sell_row_key)
			for i := 0; i < win.len; i++ {
				orig := win[i].row
				pr := w_start + i
				unsafe {
					pp[pr] = orig
					ip[orig] = pr
				}
			}
		}
	}

	mut sp_mv := m.slice_ptr.as_mut_view()!
	mut min_mv := m.slice_min_len.as_mut_view()!
	mut max_mv := m.slice_max_len.as_mut_view()!
	mut rl_mv := m.row_len.as_mut_view()!
	mut sp := unsafe { &int(sp_mv.raw_mut_ptr()) }
	mut minp := unsafe { &int(min_mv.raw_mut_ptr()) }
	mut maxp := unsafe { &int(max_mv.raw_mut_ptr()) }
	mut rlp := unsafe { &int(rl_mv.raw_mut_ptr()) }
	mut perm_ptr := unsafe { &int(nil) }
	if has_perm {
		pv := m.perm.as_view()!
		perm_ptr = unsafe { &int(pv.raw_ptr()) }
	}

	mut total_u64 := u64(0)
	for s := 0; s < n_slices; s++ {
		if total_u64 > u64(max_int) {
			return errors.new_literal(err_overflow, .invalid_input, 'sell total slot count overflow')
		}
		unsafe {
			sp[s] = int(total_u64)
		}
		r0 := s * c_h
		mut max_l := 0
		mut min_l := max_int
		for lane := 0; lane < c_h; lane++ {
			pr := r0 + lane
			mut rl := 0
			if pr < n_rows {
				orig := if has_perm { unsafe { perm_ptr[pr] } } else { pr }
				rl = unsafe { src_rp[orig + 1] - src_rp[orig] }
			}
			unsafe {
				rlp[pr] = rl
			}
			if rl > max_l {
				max_l = rl
			}
			if rl < min_l {
				min_l = rl
			}
		}
		unsafe {
			minp[s] = min_l
			maxp[s] = max_l
		}
		slice_slots := memory.checked_mul_u64(u64(max_l), u64(c_h)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'sell slice slot count overflow')
		}
		total_u64 = memory.checked_add_u64(total_u64, slice_slots) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'sell total slot count overflow')
		}
	}
	if total_u64 > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'sell total slot count overflow')
	}
	total_slots := int(total_u64)
	unsafe {
		sp[n_slices] = total_slots
	}
	m.total_slots = total_slots

	if !src.has_entries || n_nnz == 0 || total_slots == 0 {
		m.has_entries = false
		m.has_non_finite = false
		ok = true
		return m
	}

	m.col_idx = alloc_buf[i32](total_slots)!
	m.values = alloc_buf[f64](total_slots)!
	m.has_entries = true

	src_ci_v := src.col_idx.as_view()!
	src_va_v := src.values.as_view()!
	src_ci := unsafe { &int(src_ci_v.raw_ptr()) }
	src_va := unsafe { &f64(src_va_v.raw_ptr()) }

	mut dst_ci_mv := m.col_idx.as_mut_view()!
	mut dst_va_mv := m.values.as_mut_view()!
	mut dst_ci := unsafe { &i32(dst_ci_mv.raw_mut_ptr()) }
	mut dst_va := unsafe { &f64(dst_va_mv.raw_mut_ptr()) }

	mut non_finite := false
	for s := 0; s < n_slices; s++ {
		base := unsafe { sp[s] }
		r0 := s * c_h
		for lane := 0; lane < c_h; lane++ {
			pr := r0 + lane
			if pr >= n_rows {
				break
			}
			orig := if has_perm { unsafe { perm_ptr[pr] } } else { pr }
			start := unsafe { src_rp[orig] }
			rl := unsafe { src_rp[orig + 1] - start }
			mut pos := base + lane
			for j := 0; j < rl; j++ {
				v := unsafe { src_va[start + j] }
				if !math.is_finite(v) {
					non_finite = true
				}
				unsafe {
					dst_ci[pos] = i32(src_ci[start + j])
					dst_va[pos] = v
				}
				pos += c_h
			}
		}
	}
	m.has_non_finite = non_finite
	ok = true
	return m
}

// is_valid reports whether m holds a live initialized SellMatrix.
pub fn (m &SellMatrix) is_valid() bool {
	return m.initialized && m.n_rows > 0 && m.n_cols > 0 && m.c_height > 0 && m.sigma > 0
}

// rows returns the row count of m (0 if uninitialized).
pub fn (m &SellMatrix) rows() int {
	return if m.is_valid() { m.n_rows } else { 0 }
}

// cols returns the column count of m (0 if uninitialized).
pub fn (m &SellMatrix) cols() int {
	return if m.is_valid() { m.n_cols } else { 0 }
}

// nnz returns the number of true matrix entries stored in m (0 if uninitialized).
pub fn (m &SellMatrix) nnz() int {
	return if m.is_valid() { m.n_nnz } else { 0 }
}

// slice_height returns the configured SELL slice height `C` (0 if uninitialized).
pub fn (m &SellMatrix) slice_height() int {
	return if m.is_valid() { m.c_height } else { 0 }
}

// sort_window returns the configured local sorting window `sigma` (0 if uninitialized).
pub fn (m &SellMatrix) sort_window() int {
	return if m.is_valid() { m.sigma } else { 0 }
}

// slice_count returns the number of SELL slices `ceil(rows / C)` (0 if uninitialized).
pub fn (m &SellMatrix) slice_count() int {
	return if m.is_valid() { m.n_slices } else { 0 }
}

// stored_slots returns the total allocated value/index slots including padding (0 if uninitialized).
pub fn (m &SellMatrix) stored_slots() int {
	return if m.is_valid() { m.total_slots } else { 0 }
}

// padding_ratio returns `stored_slots / nnz` (`>= 1.0` for valid matrices, `1.0` when
// `nnz == 0`, `0.0` when uninitialized).
pub fn (m &SellMatrix) padding_ratio() f64 {
	if !m.is_valid() {
		return 0.0
	}
	if m.n_nnz == 0 {
		return 1.0
	}
	return f64(m.total_slots) / f64(m.n_nnz)
}

// size_bytes returns the byte footprint of all backing SELL buffers (0 if uninitialized).
pub fn (m &SellMatrix) size_bytes() u64 {
	if !m.is_valid() {
		return 0
	}
	mut total := m.slice_ptr.size_bytes() + m.slice_min_len.size_bytes() +
		m.slice_max_len.size_bytes() + m.row_len.size_bytes()
	if m.has_perm {
		total += m.perm.size_bytes() + m.inv_perm.size_bytes()
	}
	if m.has_entries {
		total += m.col_idx.size_bytes() + m.values.size_bytes()
	}
	return total
}

// get returns the entry at `(row, col)` (0.0 when structurally absent) in O(log row_nnz).
pub fn (m &SellMatrix) get(row int, col int) !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sell matrix')
	}
	if row < 0 || row >= m.n_rows || col < 0 || col >= m.n_cols {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'sell index out of bounds')
	}
	if !m.has_entries {
		return 0.0
	}
	pr := if m.has_perm { m.inv_perm.at(row)! } else { row }
	rl := m.row_len.at(pr)!
	if rl == 0 {
		return 0.0
	}
	s := pr / m.c_height
	lane := pr % m.c_height
	base := m.slice_ptr.at(s)!
	target := i32(col)
	mut lo := 0
	mut hi := rl
	for lo < hi {
		mid := lo + (hi - lo) / 2
		pos := base + mid * m.c_height + lane
		c := m.col_idx.at(pos)!
		if c == target {
			return m.values.at(pos)!
		}
		if c < target {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return 0.0
}

@[inline]
fn finalize_sell_row(row_sum f64, orig_row int, dst_ptr &f64, tmp_ptr voidptr, alpha f64, beta f64, use_beta bool, reject_nan bool) ! {
	mut out_val := alpha * row_sum
	if use_beta {
		out_val += beta * unsafe { dst_ptr[orig_row] }
	}
	if reject_nan && !math.is_finite(out_val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sell spmv output under reject policy')
	}
	if tmp_ptr != unsafe { nil } {
		unsafe {
			mut out := &f64(tmp_ptr)
			out[orig_row] = out_val
		}
	}
}

@[inline]
fn neumaier_reject_step(sv f64, comp f64, prod f64) !(f64, f64) {
	if !math.is_finite(prod) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sell spmv product under reject policy')
	}
	t := sv + prod
	if !math.is_finite(t) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sell spmv sum under reject policy')
	}
	mut nc := comp
	if math.abs(sv) >= math.abs(prod) {
		nc += (sv - t) + prod
	} else {
		nc += (prod - t) + sv
	}
	if !math.is_finite(t + nc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sell spmv sum under reject policy')
	}
	return t, nc
}

fn (m &SellMatrix) spmv_approx_c4(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool, reject_nan bool) ! {
	n := m.n_rows
	alpha := cfg.alpha
	beta := cfg.beta
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut off := base
		for j := 0; j < min_l; j++ {
			unsafe {
				a0 += vp[off] * xp[cp[off]]
				a1 += vp[off + 1] * xp[cp[off + 1]]
				a2 += vp[off + 2] * xp[cp[off + 2]]
				a3 += vp[off + 3] * xp[cp[off + 3]]
			}
			off += 4
		}
		r0 := s * 4
		if min_l < max_l {
			rl0 := unsafe { rlp[r0] }
			rl1 := unsafe { rlp[r0 + 1] }
			rl2 := unsafe { rlp[r0 + 2] }
			rl3 := unsafe { rlp[r0 + 3] }
			for j := min_l; j < max_l; j++ {
				unsafe {
					if j < rl0 {
						a0 += vp[off] * xp[cp[off]]
					}
					if j < rl1 {
						a1 += vp[off + 1] * xp[cp[off + 1]]
					}
					if j < rl2 {
						a2 += vp[off + 2] * xp[cp[off + 2]]
					}
					if j < rl3 {
						a3 += vp[off + 3] * xp[cp[off + 3]]
					}
				}
				off += 4
			}
		}
		if r0 + 3 < n {
			o0 := if m.has_perm { unsafe { pp[r0] } } else { r0 }
			o1 := if m.has_perm { unsafe { pp[r0 + 1] } } else { r0 + 1 }
			o2 := if m.has_perm { unsafe { pp[r0 + 2] } } else { r0 + 2 }
			o3 := if m.has_perm { unsafe { pp[r0 + 3] } } else { r0 + 3 }
			finalize_sell_row(a0, o0, dp, tp, alpha, beta, use_beta, reject_nan)!
			finalize_sell_row(a1, o1, dp, tp, alpha, beta, use_beta, reject_nan)!
			finalize_sell_row(a2, o2, dp, tp, alpha, beta, use_beta, reject_nan)!
			finalize_sell_row(a3, o3, dp, tp, alpha, beta, use_beta, reject_nan)!
		} else {
			vals := [a0, a1, a2, a3]!
			for lane := 0; lane < 4 && r0 + lane < n; lane++ {
				orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
				finalize_sell_row(vals[lane], orig, dp, tp, alpha, beta, use_beta,
					reject_nan)!
			}
		}
	}
}

fn (m &SellMatrix) spmv_approx_c8(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool, reject_nan bool) ! {
	n := m.n_rows
	alpha := cfg.alpha
	beta := cfg.beta
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut a4 := 0.0
		mut a5 := 0.0
		mut a6 := 0.0
		mut a7 := 0.0
		mut off := base
		for j := 0; j < min_l; j++ {
			unsafe {
				a0 += vp[off] * xp[cp[off]]
				a1 += vp[off + 1] * xp[cp[off + 1]]
				a2 += vp[off + 2] * xp[cp[off + 2]]
				a3 += vp[off + 3] * xp[cp[off + 3]]
				a4 += vp[off + 4] * xp[cp[off + 4]]
				a5 += vp[off + 5] * xp[cp[off + 5]]
				a6 += vp[off + 6] * xp[cp[off + 6]]
				a7 += vp[off + 7] * xp[cp[off + 7]]
			}
			off += 8
		}
		r0 := s * 8
		if min_l < max_l {
			rl0 := unsafe { rlp[r0] }
			rl1 := unsafe { rlp[r0 + 1] }
			rl2 := unsafe { rlp[r0 + 2] }
			rl3 := unsafe { rlp[r0 + 3] }
			rl4 := unsafe { rlp[r0 + 4] }
			rl5 := unsafe { rlp[r0 + 5] }
			rl6 := unsafe { rlp[r0 + 6] }
			rl7 := unsafe { rlp[r0 + 7] }
			for j := min_l; j < max_l; j++ {
				unsafe {
					if j < rl0 {
						a0 += vp[off] * xp[cp[off]]
					}
					if j < rl1 {
						a1 += vp[off + 1] * xp[cp[off + 1]]
					}
					if j < rl2 {
						a2 += vp[off + 2] * xp[cp[off + 2]]
					}
					if j < rl3 {
						a3 += vp[off + 3] * xp[cp[off + 3]]
					}
					if j < rl4 {
						a4 += vp[off + 4] * xp[cp[off + 4]]
					}
					if j < rl5 {
						a5 += vp[off + 5] * xp[cp[off + 5]]
					}
					if j < rl6 {
						a6 += vp[off + 6] * xp[cp[off + 6]]
					}
					if j < rl7 {
						a7 += vp[off + 7] * xp[cp[off + 7]]
					}
				}
				off += 8
			}
		}
		vals := [a0, a1, a2, a3, a4, a5, a6, a7]!
		for lane := 0; lane < 8 && r0 + lane < n; lane++ {
			orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
			finalize_sell_row(vals[lane], orig, dp, tp, alpha, beta, use_beta, reject_nan)!
		}
	}
}

fn (m &SellMatrix) spmv_approx_generic(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool, reject_nan bool) ! {
	n := m.n_rows
	c := m.c_height
	alpha := cfg.alpha
	beta := cfg.beta
	mut acc := [max_sell_slice_height]f64{}
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		for lane := 0; lane < c; lane++ {
			acc[lane] = 0.0
		}
		mut off := base
		for j := 0; j < min_l; j++ {
			for lane := 0; lane < c; lane++ {
				unsafe {
					acc[lane] += vp[off + lane] * xp[cp[off + lane]]
				}
			}
			off += c
		}
		r0 := s * c
		if min_l < max_l {
			for j := min_l; j < max_l; j++ {
				for lane := 0; lane < c; lane++ {
					if j < unsafe { rlp[r0 + lane] } {
						unsafe {
							acc[lane] += vp[off + lane] * xp[cp[off + lane]]
						}
					}
				}
				off += c
			}
		}
		for lane := 0; lane < c && r0 + lane < n; lane++ {
			orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
			finalize_sell_row(acc[lane], orig, dp, tp, alpha, beta, use_beta, reject_nan)!
		}
	}
}

fn (m &SellMatrix) spmv_strict_reject_c4(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool) ! {
	n := m.n_rows
	alpha := cfg.alpha
	beta := cfg.beta
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		mut s0 := 0.0
		mut c0 := 0.0
		mut s1 := 0.0
		mut c1 := 0.0
		mut s2 := 0.0
		mut c2 := 0.0
		mut s3 := 0.0
		mut c3 := 0.0
		mut off := base
		for j := 0; j < min_l; j++ {
			s0, c0 = neumaier_reject_step(s0, c0, unsafe { vp[off] * xp[cp[off]] })!
			s1, c1 = neumaier_reject_step(s1, c1, unsafe { vp[off + 1] * xp[cp[off + 1]] })!
			s2, c2 = neumaier_reject_step(s2, c2, unsafe { vp[off + 2] * xp[cp[off + 2]] })!
			s3, c3 = neumaier_reject_step(s3, c3, unsafe { vp[off + 3] * xp[cp[off + 3]] })!
			off += 4
		}
		r0 := s * 4
		if min_l < max_l {
			rl0 := unsafe { rlp[r0] }
			rl1 := unsafe { rlp[r0 + 1] }
			rl2 := unsafe { rlp[r0 + 2] }
			rl3 := unsafe { rlp[r0 + 3] }
			for j := min_l; j < max_l; j++ {
				if j < rl0 {
					s0, c0 = neumaier_reject_step(s0, c0, unsafe { vp[off] * xp[cp[off]] })!
				}
				if j < rl1 {
					s1, c1 = neumaier_reject_step(s1, c1, unsafe { vp[off + 1] * xp[cp[off + 1]] })!
				}
				if j < rl2 {
					s2, c2 = neumaier_reject_step(s2, c2, unsafe { vp[off + 2] * xp[cp[off + 2]] })!
				}
				if j < rl3 {
					s3, c3 = neumaier_reject_step(s3, c3, unsafe { vp[off + 3] * xp[cp[off + 3]] })!
				}
				off += 4
			}
		}
		vals := [s0 + c0, s1 + c1, s2 + c2, s3 + c3]!
		for lane := 0; lane < 4 && r0 + lane < n; lane++ {
			orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
			finalize_sell_row(vals[lane], orig, dp, tp, alpha, beta, use_beta, true)!
		}
	}
}

fn (m &SellMatrix) spmv_strict_reject_generic(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool) ! {
	n := m.n_rows
	c := m.c_height
	alpha := cfg.alpha
	beta := cfg.beta
	mut sums := [max_sell_slice_height]f64{}
	mut comps := [max_sell_slice_height]f64{}
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		for lane := 0; lane < c; lane++ {
			sums[lane] = 0.0
			comps[lane] = 0.0
		}
		mut off := base
		for j := 0; j < min_l; j++ {
			for lane := 0; lane < c; lane++ {
				sums[lane], comps[lane] = neumaier_reject_step(sums[lane], comps[lane],
					unsafe { vp[off + lane] * xp[cp[off + lane]] })!
			}
			off += c
		}
		r0 := s * c
		if min_l < max_l {
			for j := min_l; j < max_l; j++ {
				for lane := 0; lane < c; lane++ {
					if j < unsafe { rlp[r0 + lane] } {
						sums[lane], comps[lane] = neumaier_reject_step(sums[lane], comps[lane],
							unsafe { vp[off + lane] * xp[cp[off + lane]] })!
					}
				}
				off += c
			}
		}
		for lane := 0; lane < c && r0 + lane < n; lane++ {
			orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
			finalize_sell_row(sums[lane] + comps[lane], orig, dp, tp, alpha, beta,
				use_beta, true)!
		}
	}
}

fn (m &SellMatrix) spmv_strict_propagate(xp &f64, dp &f64, tp voidptr, sp &int, minp &int, maxp &int, rlp &int, pp &int, cp &i32, vp &f64, cfg SpMvConfig, use_beta bool) ! {
	n := m.n_rows
	c := m.c_height
	alpha := cfg.alpha
	beta := cfg.beta
	mut accs := [max_sell_slice_height]numeric.Accumulator{}
	for s := 0; s < m.n_slices; s++ {
		base := unsafe { sp[s] }
		min_l := unsafe { minp[s] }
		max_l := unsafe { maxp[s] }
		for lane := 0; lane < c; lane++ {
			accs[lane] = numeric.new_accumulator(.propagate)!
		}
		mut off := base
		for j := 0; j < min_l; j++ {
			for lane := 0; lane < c; lane++ {
				accs[lane].add(unsafe { vp[off + lane] * xp[cp[off + lane]] })!
			}
			off += c
		}
		r0 := s * c
		if min_l < max_l {
			for j := min_l; j < max_l; j++ {
				for lane := 0; lane < c; lane++ {
					if j < unsafe { rlp[r0 + lane] } {
						accs[lane].add(unsafe { vp[off + lane] * xp[cp[off + lane]] })!
					}
				}
				off += c
			}
		}
		for lane := 0; lane < c && r0 + lane < n; lane++ {
			orig := if m.has_perm { unsafe { pp[r0 + lane] } } else { r0 + lane }
			row_sum := accs[lane].sum()!
			finalize_sell_row(row_sum, orig, dp, tp, alpha, beta, use_beta, false)!
		}
	}
}

// mul_vec_into computes `dst = cfg.alpha * (m * x) + cfg.beta * dst` error-atomically.
// When `cfg.beta == 0.0` (including `-0.0`), overwrites `dst` without reading or validating
// prior `dst` values (shape and overlap are still enforced). Padding slots are never
// multiplied by `x`, preserving bit-exact parity with `Csr.mul_vec_into`.
pub fn (m &SellMatrix) mul_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sell matrix')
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
	if !m.has_entries {
		spmv_empty_into(mut dst, cfg, 'non-finite sell spmv output under reject policy')!
		return
	}
	if f64_slices_overlap(x, dst) {
		// vlint:allow(mem-into-direct-alloc): Publishing an earlier slice may overwrite inputs required by a later slice.
		mut tmp := []f64{len: m.n_rows}
		defer {
			unsafe { tmp.free() }
		}
		m.spmv_rows(x, dst, tmp.data, cfg, use_beta)!
		for r in 0 .. m.n_rows {
			dst[r] = tmp[r]
		}
		return
	}
	if cfg.nan_policy == .reject {
		m.spmv_rows(x, dst, unsafe { nil }, cfg, use_beta)!
	}
	m.spmv_rows(x, dst, dst.data, cfg, use_beta)!
}

fn (m &SellMatrix) spmv_rows(x []f64, dst []f64, tp voidptr, cfg SpMvConfig, use_beta bool) ! {
	sp_v := m.slice_ptr.as_view()!
	min_v := m.slice_min_len.as_view()!
	max_v := m.slice_max_len.as_view()!
	rl_v := m.row_len.as_view()!
	ci_v := m.col_idx.as_view()!
	va_v := m.values.as_view()!
	sp := unsafe { &int(sp_v.raw_ptr()) }
	minp := unsafe { &int(min_v.raw_ptr()) }
	maxp := unsafe { &int(max_v.raw_ptr()) }
	rlp := unsafe { &int(rl_v.raw_ptr()) }
	cp := unsafe { &i32(ci_v.raw_ptr()) }
	vp := unsafe { &f64(va_v.raw_ptr()) }
	mut pp := unsafe { &int(nil) }
	if m.has_perm {
		pv := m.perm.as_view()!
		pp = unsafe { &int(pv.raw_ptr()) }
	}
	xp := unsafe { &f64(x.data) }
	dp := unsafe { &f64(dst.data) }
	reject_nan := cfg.nan_policy == .reject

	if cfg.fp_mode == .strict {
		if reject_nan {
			if m.c_height == 4 {
				m.spmv_strict_reject_c4(xp, dp, tp, sp, minp, maxp, rlp, pp, cp, vp,
					cfg, use_beta)!
			} else {
				m.spmv_strict_reject_generic(xp, dp, tp, sp, minp, maxp, rlp, pp,
					cp, vp, cfg, use_beta)!
			}
		} else {
			m.spmv_strict_propagate(xp, dp, tp, sp, minp, maxp, rlp, pp, cp, vp, cfg,
				use_beta)!
		}
	} else {
		if m.c_height == 4 {
			m.spmv_approx_c4(xp, dp, tp, sp, minp, maxp, rlp, pp, cp, vp, cfg, use_beta,
				reject_nan)!
		} else if m.c_height == 8 {
			m.spmv_approx_c8(xp, dp, tp, sp, minp, maxp, rlp, pp, cp, vp, cfg, use_beta,
				reject_nan)!
		} else {
			m.spmv_approx_generic(xp, dp, tp, sp, minp, maxp, rlp, pp, cp, vp, cfg,
				use_beta, reject_nan)!
		}
	}
}

// mul_vec allocates and returns `tensor.Tensor[f64]` holding `cfg.alpha * (m * x)`.
pub fn (m &SellMatrix) mul_vec(x []f64, cfg SpMvConfig) !tensor.Tensor[f64] {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sell matrix')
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

// mul_trans_vec_into computes `dst = cfg.alpha * (m^T * x) + cfg.beta * dst` error-atomically
// in canonical row-major order, matching `Csr.mul_trans_vec_into` bit-for-bit.
pub fn (m &SellMatrix) mul_trans_vec_into(x []f64, mut dst []f64, cfg SpMvConfig) ! {
	cfg.validate()!
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sell matrix')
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
	output_error := 'non-finite sell transpose spmv output under reject policy'
	if !m.has_entries {
		spmv_empty_into(mut dst, cfg, output_error)!
		return
	}
	sp_v := m.slice_ptr.as_view()!
	rl_v := m.row_len.as_view()!
	ci_v := m.col_idx.as_view()!
	va_v := m.values.as_view()!
	sp := unsafe { &int(sp_v.raw_ptr()) }
	rlp := unsafe { &int(rl_v.raw_ptr()) }
	cp := unsafe { &i32(ci_v.raw_ptr()) }
	vp := unsafe { &f64(va_v.raw_ptr()) }
	mut ip := unsafe { &int(nil) }
	if m.has_perm {
		iv := m.inv_perm.as_view()!
		ip = unsafe { &int(iv.raw_ptr()) }
	}
	c_h := m.c_height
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
			pr := if m.has_perm { unsafe { ip[r] } } else { r }
			rl := unsafe { rlp[pr] }
			if rl == 0 {
				continue
			}
			mut pos := unsafe { sp[pr / c_h] } + (pr % c_h)
			for j := 0; j < rl; j++ {
				col := int(unsafe { cp[pos] })
				prod := unsafe { vp[pos] } * xr
				if _ := accs[col].add(prod) {
				} else {
					errors.destroy_error(err)
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sell transpose spmv product under reject policy')
				}
				pos += c_h
			}
		}
		spmv_finish_strict(accs, mut dst, cfg, 'non-finite sell transpose spmv sum under reject policy',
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
		pr := if m.has_perm { unsafe { ip[r] } } else { r }
		rl := unsafe { rlp[pr] }
		if rl == 0 {
			continue
		}
		mut pos := unsafe { sp[pr / c_h] } + (pr % c_h)
		for j := 0; j < rl; j++ {
			col := int(unsafe { cp[pos] })
			sums[col] += unsafe { vp[pos] } * xr
			pos += c_h
		}
	}
	spmv_finish_approx(mut sums, mut dst, cfg, staged, output_error)!
}

// to_csr converts m back into an exact canonical `Csr` matrix without mutating m.
pub fn (m &SellMatrix) to_csr() !Csr {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sell matrix')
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
	sp_v := m.slice_ptr.as_view()!
	rl_v := m.row_len.as_view()!
	sci_v := m.col_idx.as_view()!
	sva_v := m.values.as_view()!
	sp := unsafe { &int(sp_v.raw_ptr()) }
	rlp := unsafe { &int(rl_v.raw_ptr()) }
	scp := unsafe { &i32(sci_v.raw_ptr()) }
	svp := unsafe { &f64(sva_v.raw_ptr()) }
	mut ip := unsafe { &int(nil) }
	if m.has_perm {
		iv := m.inv_perm.as_view()!
		ip = unsafe { &int(iv.raw_ptr()) }
	}
	mut rp_mv := rp.as_mut_view()!
	mut ci_mv := ci.as_mut_view()!
	mut va_mv := vals.as_mut_view()!
	mut rpp := unsafe { &int(rp_mv.raw_mut_ptr()) }
	mut cip := unsafe { &int(ci_mv.raw_mut_ptr()) }
	mut vap := unsafe { &f64(va_mv.raw_mut_ptr()) }
	c_h := m.c_height
	mut cursor := 0
	unsafe {
		rpp[0] = 0
	}
	for r := 0; r < m.n_rows; r++ {
		pr := if m.has_perm { unsafe { ip[r] } } else { r }
		rl := unsafe { rlp[pr] }
		if rl > 0 {
			mut pos := unsafe { sp[pr / c_h] } + (pr % c_h)
			for j := 0; j < rl; j++ {
				unsafe {
					cip[cursor] = int(scp[pos])
					vap[cursor] = svp[pos]
				}
				cursor++
				pos += c_h
			}
		}
		unsafe {
			rpp[r + 1] = cursor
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

// destroy releases all buffers owned by m idempotently (including partial
// initialization states on allocation failure).
pub fn (mut m SellMatrix) destroy() {
	m.slice_ptr.destroy()
	m.slice_min_len.destroy()
	m.slice_max_len.destroy()
	m.row_len.destroy()
	m.perm.destroy()
	m.inv_perm.destroy()
	m.col_idx.destroy()
	m.values.destroy()
	m = SellMatrix{}
}
