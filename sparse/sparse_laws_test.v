module sparse

import base.errors
import kernels
import kernels.numeric
import linalg
import math

struct LcgState {
mut:
	v u64
}

fn (mut s LcgState) next() u64 {
	s.v = s.v * 6364136223846793005 + 1442695040888963407
	return s.v
}

fn (mut s LcgState) unit() f64 {
	r := s.next() >> 11
	return (f64(r) / f64(u64(1) << 53)) * 2.0 - 1.0
}

fn test_sparse_error_code_range() {
	assert err_invalid_policy >= 230500 && err_unsupported_device <= 230999
}

fn test_law_spmv_and_transpose_match_dense_gemv_oracle() {
	mut rng := LcgState{
		v: u64(0x9e3779b97f4a7c15)
	}
	shapes := [
		[4, 5],
		[6, 3],
		[5, 5],
	]
	defer {
		unsafe {
			for s in shapes {
				s.free()
			}
			shapes.free()
		}
	}
	for sh in shapes {
		rows := sh[0]
		cols := sh[1]
		bcfg := strict_builder_config(rows, cols, rows * cols * 2) or { panic(err) }
		mut b := new_sparse_builder(bcfg) or { panic(err) }
		mut dense_ref := []f64{len: rows * cols, init: 0.0}
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				if (rng.next() % 3) != 0 {
					val := rng.unit() * 3.0
					b.add(r, c, val) or { panic(err) }
					dense_ref[r * cols + c] += val
				}
			}
		}
		mut csr := b.build_csr() or { panic(err) }
		mut csc := b.build_csc() or { panic(err) }
		mut dense := linalg.new_matrix(i64(rows), i64(cols), dense_ref, .row_major) or {
			panic(err)
		}
		unsafe { dense_ref.free() }

		mut x := []f64{len: cols, init: 0.0}
		mut y0 := []f64{len: rows, init: 0.0}
		mut y_csr := []f64{len: rows, init: 0.0}
		mut y_csc := []f64{len: rows, init: 0.0}
		for i := 0; i < cols; i++ {
			x[i] = rng.unit() * 2.0
		}
		for i := 0; i < rows; i++ {
			v := rng.unit()
			y0[i] = v
			y_csr[i] = v
			y_csc[i] = v
		}
		mut tx := linalg.new_vector(x) or { panic(err) }
		mut ty := linalg.new_vector(y0) or { panic(err) }

		cfg := SpMvConfig{
			fp_mode:      .strict
			nan_policy:   .reject
			alias_policy: .forbid_overlap
			alpha:        1.75
			beta:         -0.5
		}
		csr.mul_vec_into(x, mut y_csr, cfg) or { panic(err) }
		csc.mul_vec_into(x, mut y_csc, cfg) or { panic(err) }
		mut ty_mv := ty.as_mut_view() or { panic(err) }
		linalg.gemv_into(dense.as_view() or { panic(err) }, tx.as_view() or { panic(err) }, mut
			ty_mv, .no_trans, cfg.alpha, cfg.beta, .strict, .reject) or { panic(err) }

		for i := 0; i < rows; i++ {
			ref := ty.at_1d(i64(i)) or { panic(err) }
			assert math.abs(y_csr[i] - ref) < 1e-12
			assert math.abs(y_csc[i] - ref) < 1e-12
		}

		// Transpose oracle
		mut xt := []f64{len: rows, init: 0.0}
		mut yt0 := []f64{len: cols, init: 0.0}
		mut yt_csr := []f64{len: cols, init: 0.0}
		for i := 0; i < rows; i++ {
			xt[i] = rng.unit() * 2.0
		}
		for i := 0; i < cols; i++ {
			v := rng.unit()
			yt0[i] = v
			yt_csr[i] = v
		}
		mut txt := linalg.new_vector(xt) or { panic(err) }
		mut tyt := linalg.new_vector(yt0) or { panic(err) }
		csr.mul_trans_vec_into(xt, mut yt_csr, cfg) or { panic(err) }
		mut tyt_mv := tyt.as_mut_view() or { panic(err) }
		linalg.gemv_into(dense.as_view() or { panic(err) }, txt.as_view() or { panic(err) }, mut
			tyt_mv, .trans, cfg.alpha, cfg.beta, .strict, .reject) or { panic(err) }
		for i := 0; i < cols; i++ {
			ref := tyt.at_1d(i64(i)) or { panic(err) }
			assert math.abs(yt_csr[i] - ref) < 1e-12
		}

		b.destroy()
		csr.destroy()
		csc.destroy()
		dense.destroy()
		tx.destroy()
		ty.destroy()
		txt.destroy()
		tyt.destroy()
		unsafe {
			x.free()
			y0.free()
			y_csr.free()
			y_csc.free()
			xt.free()
			yt0.free()
			yt_csr.free()
		}
	}
}

fn test_law_format_roundtrip_and_double_transpose() {
	bcfg := strict_builder_config(4, 5, 16) or { panic(err) }
	mut b := new_sparse_builder(bcfg) or { panic(err) }
	defer {
		b.destroy()
	}
	b.add(2, 4, -3.5) or { panic(err) }
	b.add(0, 1, 2.25) or { panic(err) }
	b.add(3, 0, 1.5) or { panic(err) }
	b.add(1, 3, -4.0) or { panic(err) }
	mut coo := b.build_coo() or { panic(err) }
	mut csr1 := coo.to_csr(.sum, .drop_exact_zero, 0.0, .reject) or { panic(err) }
	mut csc := csr1.to_csc() or { panic(err) }
	mut csr2 := csc.to_csr() or { panic(err) }
	mut t1 := csr1.transpose() or { panic(err) }
	mut t2 := t1.transpose() or { panic(err) }
	defer {
		coo.destroy()
		csr1.destroy()
		csc.destroy()
		csr2.destroy()
		t1.destroy()
		t2.destroy()
	}
	assert csr1.rows() == csr2.rows() && csr1.cols() == csr2.cols() && csr1.nnz() == csr2.nnz()
	assert t2.rows() == csr1.rows() && t2.cols() == csr1.cols() && t2.nnz() == csr1.nnz()
	for r := 0; r < 4; r++ {
		for c := 0; c < 5; c++ {
			v1 := csr1.get(r, c) or { panic(err) }
			v2 := csr2.get(r, c) or { panic(err) }
			vt := t2.get(r, c) or { panic(err) }
			assert v1 == v2 && v1 == vt
		}
	}
}

fn test_law_duplicate_permutation_and_preconditioner_identities() {
	// Duplicate .sum permutation invariance
	cfg := BuilderConfig{
		rows:             2
		cols:             2
		max_entries:      6
		duplicate_policy: .sum
		zero_drop:        .keep
		drop_tol:         0.0
		nan_policy:       .reject
	}
	mut b1 := new_sparse_builder(cfg) or { panic(err) }
	mut b2 := new_sparse_builder(cfg) or { panic(err) }
	defer {
		b1.destroy()
		b2.destroy()
	}
	b1.add(0, 1, 1e16) or { panic(err) }
	b1.add(0, 1, 1.0) or { panic(err) }
	b1.add(0, 1, -1e16) or { panic(err) }

	b2.add(0, 1, -1e16) or { panic(err) }
	b2.add(0, 1, 1e16) or { panic(err) }
	b2.add(0, 1, 1.0) or { panic(err) }

	mut c1 := b1.build_csr() or { panic(err) }
	mut c2 := b2.build_csr() or { panic(err) }
	defer {
		c1.destroy()
		c2.destroy()
	}
	assert (c1.get(0, 1) or { panic(err) }) == 1.0
	assert (c2.get(0, 1) or { panic(err) }) == 1.0

	// SSOR symmetry on symmetric SPD matrix
	rp := [0, 2, 5, 7]
	ci := [0, 1, 0, 1, 2, 1, 2]
	vals := [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0]
	x := [1.0, -2.0, 0.5]
	y := [0.25, 1.5, -1.0]
	mut mx := [0.0, 0.0, 0.0]
	mut my := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp.free()
			ci.free()
			vals.free()
			x.free()
			y.free()
			mx.free()
			my.free()
		}
	}
	mut a := new_csr(3, 3, rp, ci, vals, .reject) or { panic(err) }
	mut ssor := new_preconditioner(&a, strict_ssor_config(0.75, 1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		a.destroy()
		ssor.destroy()
	}
	ssor.apply_into(x, mut mx, .forbid_overlap) or { panic(err) }
	ssor.apply_into(y, mut my, .forbid_overlap) or { panic(err) }
	mut lhs := 0.0
	mut rhs := 0.0
	for i := 0; i < 3; i++ {
		lhs += x[i] * my[i]
		rhs += mx[i] * y[i]
	}
	assert math.abs(lhs - rhs) < 1e-12

	// Jacobi diagonal identity D * apply(r) == r and ILU(0) exact tridiagonal A * apply(r) == r
	rp_d := [0, 1, 2, 3]
	ci_d := [0, 1, 2]
	v_d := [2.0, -5.0, 4.0]
	r_d := [6.0, 10.0, -8.0]
	mut dst_jac := [0.0, 0.0, 0.0]
	mut dst_ilu := [0.0, 0.0, 0.0]
	mut dst_chk := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp_d.free()
			ci_d.free()
			v_d.free()
			r_d.free()
			dst_jac.free()
			dst_ilu.free()
			dst_chk.free()
		}
	}
	mut ad := new_csr(3, 3, rp_d, ci_d, v_d, .reject) or { panic(err) }
	mut p_jac := new_preconditioner(&ad, strict_jacobi_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	mut p_ilu_d := new_preconditioner(&ad, strict_ilu0_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	mut p_ilu_a := new_preconditioner(&a, strict_ilu0_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		ad.destroy()
		p_jac.destroy()
		p_ilu_d.destroy()
		p_ilu_a.destroy()
	}
	p_jac.apply_into(r_d, mut dst_jac, .forbid_overlap) or { panic(err) }
	p_ilu_d.apply_into(r_d, mut dst_ilu, .forbid_overlap) or { panic(err) }
	for i := 0; i < 3; i++ {
		assert math.abs(v_d[i] * dst_jac[i] - r_d[i]) < 1e-12
		assert math.abs(v_d[i] * dst_ilu[i] - r_d[i]) < 1e-12
	}
	p_ilu_a.apply_into(x, mut dst_ilu, .forbid_overlap) or { panic(err) }
	a.mul_vec_into(dst_ilu, mut dst_chk, strict_spmv_config()) or { panic(err) }
	for i := 0; i < 3; i++ {
		assert math.abs(dst_chk[i] - x[i]) < 1e-12
	}
}

struct RefCompressed {
	ptr    []int
	minors []int
	vals   []f64
	has_dp bool
}

fn (mut r RefCompressed) free_all() {
	unsafe {
		r.ptr.free()
		r.minors.free()
		r.vals.free()
	}
}

// Independent reference COO->CSR/CSC oracle sorting `(major, minor, orig_idx)`
// directly without sharing any code with `normalize_triplets_compressed`.
fn reference_coo_normalize(major_dim int, majors []int, minors []int, vals []f64, dup DuplicatePolicy, zero_drop ZeroDropPolicy, drop_tol f64, nan_policy kernels.NanPolicy) !RefCompressed {
	n := majors.len
	mut ord := []int{len: n, init: index}
	defer {
		unsafe { ord.free() }
	}
	// Simple O(n^2) insertion sort by (major, minor, orig_idx) as independent oracle
	for i := 1; i < n; i++ {
		key := ord[i]
		kmaj := majors[key]
		kmin := minors[key]
		mut j := i
		for j > 0 {
			prev := ord[j - 1]
			pmaj := majors[prev]
			pmin := minors[prev]
			if pmaj > kmaj || (pmaj == kmaj && (pmin > kmin || (pmin == kmin && prev > key))) {
				ord[j] = prev
				j--
			} else {
				break
			}
		}
		ord[j] = key
	}

	mut ptr := []int{len: major_dim + 1, init: 0}
	mut out_min := []int{cap: n}
	mut out_val := []f64{cap: n}
	mut ok := false
	defer {
		if !ok {
			unsafe {
				ptr.free()
				out_min.free()
				out_val.free()
			}
		}
	}
	mut has_dp := false
	mut idx := 0
	for idx < n {
		first := ord[idx]
		maj := majors[first]
		min := minors[first]
		mut end := idx + 1
		for end < n && majors[ord[end]] == maj && minors[ord[end]] == min {
			end++
		}
		glen := end - idx
		if glen > 1 {
			has_dp = true
		}
		mut agg := 0.0
		match dup {
			.reject {
				if glen > 1 {
					return errors.new_literal(err_duplicate_entry, .conflict, 'ref dup')
				}
				agg = vals[first]
			}
			.replace {
				agg = vals[ord[end - 1]]
			}
			.sum {
				if glen == 1 {
					agg = vals[first]
				} else {
					mut acc := numeric.new_accumulator(nan_policy)!
					for g := idx; g < end; g++ {
						acc.add(vals[ord[g]])!
					}
					agg = acc.sum()!
				}
			}
			.unset {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'ref unset')
			}
		}
		if nan_policy == .reject && !math.is_finite(agg) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'ref nan')
		}
		mut drop := false
		if zero_drop == .drop_exact_zero && agg == 0.0 {
			drop = true
		} else if zero_drop == .drop_below_tol && math.abs(agg) <= drop_tol {
			drop = true
		}
		if !drop {
			ptr[maj + 1]++
			out_min << min
			out_val << agg
		}
		idx = end
	}
	for r := 0; r < major_dim; r++ {
		ptr[r + 1] += ptr[r]
	}
	ok = true
	return RefCompressed{
		ptr:    ptr
		minors: out_min
		vals:   out_val
		has_dp: has_dp
	}
}

fn f64_bits_match(a f64, b f64) bool {
	if math.is_nan(a) && math.is_nan(b) {
		return true
	}
	return math.f64_bits(a) == math.f64_bits(b)
}

fn verify_csr_matches_ref(csr &Csr, ref &RefCompressed) {
	assert csr.nnz() == ref.vals.len
	for r := 0; r <= csr.rows(); r++ {
		got_p := csr.row_ptr.at(r) or { panic(err) }
		assert got_p == ref.ptr[r]
	}
	if csr.nnz() > 0 {
		for k := 0; k < csr.nnz(); k++ {
			got_c := csr.col_idx.at(k) or { panic(err) }
			got_v := csr.values.at(k) or { panic(err) }
			assert got_c == ref.minors[k]
			assert f64_bits_match(got_v, ref.vals[k])
		}
	}
}

fn verify_csc_matches_ref(csc &Csc, ref &RefCompressed) {
	assert csc.nnz() == ref.vals.len
	for col := 0; col <= csc.cols(); col++ {
		got_p := csc.col_ptr.at(col) or { panic(err) }
		assert got_p == ref.ptr[col]
	}
	if csc.nnz() > 0 {
		for k := 0; k < csc.nnz(); k++ {
			got_r := csc.row_idx.at(k) or { panic(err) }
			got_v := csc.values.at(k) or { panic(err) }
			assert got_r == ref.minors[k]
			assert f64_bits_match(got_v, ref.vals[k])
		}
	}
}

fn run_coo_oracle_case_with_nan(rows int, cols int, r_idx []int, c_idx []int, vals []f64, nan_policy kernels.NanPolicy) {
	mut coo := new_coo(rows, cols, r_idx, c_idx, vals, nan_policy) or { panic(err) }
	defer {
		coo.destroy()
	}
	dups := [DuplicatePolicy.sum, .replace, .reject]
	drops := [ZeroDropPolicy.keep, .drop_exact_zero, .drop_below_tol]
	defer {
		unsafe {
			dups.free()
			drops.free()
		}
	}
	for dup in dups {
		for drop in drops {
			tol := if drop == .drop_below_tol { 0.5 } else { 0.0 }
			// CSR oracle
			if mut ref_csr := reference_coo_normalize(rows, r_idx, c_idx, vals, dup, drop,
				tol, nan_policy)
			{
				assert coo.has_duplicates() == ref_csr.has_dp
				mut got_csr := coo.to_csr(dup, drop, tol, nan_policy) or { panic(err) }
				verify_csr_matches_ref(&got_csr, &ref_csr)
				got_csr.destroy()
				ref_csr.free_all()
			} else {
				exp_code := errors.code_of(err)
				errors.destroy_error(err)
				if mut _ := coo.to_csr(dup, drop, tol, nan_policy) {
					assert false
				} else {
					assert errors.code_of(err) == exp_code
					errors.destroy_error(err)
				}
			}
			// CSC oracle
			if mut ref_csc := reference_coo_normalize(cols, c_idx, r_idx, vals, dup, drop,
				tol, nan_policy)
			{
				mut got_csc := coo.to_csc(dup, drop, tol, nan_policy) or { panic(err) }
				verify_csc_matches_ref(&got_csc, &ref_csc)
				got_csc.destroy()
				ref_csc.free_all()
			} else {
				exp_code := errors.code_of(err)
				errors.destroy_error(err)
				if mut _ := coo.to_csc(dup, drop, tol, nan_policy) {
					assert false
				} else {
					assert errors.code_of(err) == exp_code
					errors.destroy_error(err)
				}
			}
		}
	}
}

fn run_coo_oracle_case(rows int, cols int, r_idx []int, c_idx []int, vals []f64) {
	run_coo_oracle_case_with_nan(rows, cols, r_idx, c_idx, vals, .reject)
}

fn test_law_coo_to_csr_and_csc_bit_exact_against_independent_oracle() {
	mut rng := LcgState{
		v: u64(0x13579bdf2468ace0)
	}
	// Diverse rectangular shapes including empty rows, skewed dense rows (> 32 entries), and duplicates
	shapes := [
		[1, 1, 0],
		[5, 3, 25],
		[3, 9, 40],
		[8, 60, 120],
		[6, 50, 95],
	]
	defer {
		unsafe {
			for s in shapes {
				s.free()
			}
			shapes.free()
		}
	}
	for idx, sh in shapes {
		rows := sh[0]
		cols := sh[1]
		nnz := sh[2]
		mut r_idx := []int{cap: nnz}
		mut c_idx := []int{cap: nnz}
		mut vals := []f64{cap: nnz}
		for i := 0; i < nnz; i++ {
			// Concentrate entries on row 1 for skewed dense-row shapes (idx >= 3)
			mut r := int(rng.next() % u64(rows))
			if idx >= 3 && (i % 5) != 0 {
				r = 1
			}
			mut c := int(rng.next() % u64(cols))
			// Inject exact duplicates every 4th entry
			if i > 0 && (i % 4) == 0 {
				prev := int(rng.next() % u64(i))
				r = r_idx[prev]
				c = c_idx[prev]
			}
			pick := int(rng.next() % 10)
			v := match pick {
				0 { 0.0 }
				1 { -0.0 }
				2 { 0.5 } // exact boundary for drop_tol == 0.5
				3 { -0.5 }
				4 { 0.25 }
				5 { -0.25 }
				else { f64(int(rng.next() % 17) - 8) * 0.25 }
			}
			r_idx << r
			c_idx << c
			vals << v
		}
		run_coo_oracle_case(rows, cols, r_idx, c_idx, vals)
		unsafe {
			r_idx.free()
			c_idx.free()
			vals.free()
		}
	}
}

fn test_law_coo_merge_degrees_order_sensitive_and_propagate_oracle() {
	// 1. Exact transition degrees across insertion sort (<=32) and ping-pong merge sort
	//    (odd & even passes: 33, 48, 64 -> 2 passes; 65, 128 -> 3 passes; 129 -> 4 passes)
	//    exercised in BOTH CSR (single dense row) and CSC (transposed single dense col)
	//    with order-sensitive non-dyadic values and duplicates spanning run boundaries.
	degrees := [32, 33, 48, 64, 65, 128, 129]
	defer {
		unsafe { degrees.free() }
	}
	mut rng := LcgState{
		v: u64(0xabcdef0123456789)
	}
	for deg in degrees {
		mut r_row := []int{cap: deg}
		mut c_row := []int{cap: deg}
		mut v_row := []f64{cap: deg}
		for i := 0; i < deg; i++ {
			r_row << 1
			// Unsorted columns with duplicates at indices spanning run boundaries (0, 15, 16, 31, 32, ...)
			col := if (i % 7) == 0 {
				(i / 7) % 5
			} else {
				(deg - 1 - i) % (deg / 2 + 1)
			}
			c_row << col
			// Order-sensitive non-dyadic / large-dynamic-range values
			v := match i % 6 {
				0 { 1e16 }
				1 { 0.1 }
				2 { -1e16 }
				3 { 0.2 }
				4 { 1e-16 }
				else { f64(int(rng.next() % 11) - 5) * 0.3 }
			}
			v_row << v
		}
		// Dense row (exercises CSR merge at exact `deg`)
		run_coo_oracle_case(3, deg + 2, r_row, c_row, v_row)
		// Transposed dense column (exercises CSC merge at exact `deg`)
		run_coo_oracle_case(deg + 2, 3, c_row, r_row, v_row)
		unsafe {
			r_row.free()
			c_row.free()
			v_row.free()
		}
	}

	// 2. Explicit order-sensitive .sum duplicate groups verifying insertion-order bit parity
	or_r := [0, 0, 0, 0, 1, 1, 1, 1]
	or_c := [0, 0, 0, 0, 1, 1, 1, 1]
	or_v := [1e16, 0.1, 0.2, -1e16, 0.3, -0.3, 1e-17, 0.1]
	defer {
		unsafe {
			or_r.free()
			or_c.free()
			or_v.free()
		}
	}
	run_coo_oracle_case(2, 2, or_r, or_c, or_v)

	// 3. nan_policy == .propagate differential sweep with NaN, +Inf, -Inf, -0.0, +0.0
	pr_r := [1, 0, 1, 0, 2, 2, 0, 1, 2]
	pr_c := [0, 1, 0, 1, 0, 0, 0, 1, 1]
	pr_v := [math.nan(), math.inf(1), 1.0, math.inf(-1), -0.0, 0.0, -0.0, math.inf(1), 0.5]
	defer {
		unsafe {
			pr_r.free()
			pr_c.free()
			pr_v.free()
		}
	}
	run_coo_oracle_case_with_nan(3, 2, pr_r, pr_c, pr_v, .propagate)
}

fn verify_sell_matches_csr(csr &Csr, c_h int, sig int, x []f64, xt []f64, init_y []f64, init_yt []f64) {
	scfg := strict_sell_config(c_h, sig) or { panic(err) }
	mut sell := new_sell_from_csr(csr, scfg) or { panic(err) }
	defer {
		sell.destroy()
	}
	assert sell.rows() == csr.rows() && sell.cols() == csr.cols() && sell.nnz() == csr.nnz()
	assert sell.padding_ratio() >= 1.0
	assert sell.size_bytes() > 0

	// Round-trip to_csr matches original Csr bit-for-bit
	mut rt := sell.to_csr() or { panic(err) }
	defer {
		rt.destroy()
	}
	assert rt.rows() == csr.rows() && rt.cols() == csr.cols() && rt.nnz() == csr.nnz()
	for r := 0; r <= csr.rows(); r++ {
		assert (rt.row_ptr.at(r) or { panic(err) }) == (csr.row_ptr.at(r) or { panic(err) })
	}
	for k := 0; k < csr.nnz(); k++ {
		assert (rt.col_idx.at(k) or { panic(err) }) == (csr.col_idx.at(k) or { panic(err) })
		assert f64_bits_match(rt.values.at(k) or { panic(err) }, csr.values.at(k) or { panic(err) })
	}

	// Pointwise get parity on sampled coordinates
	for r := 0; r < csr.rows(); r += if csr.rows() > 12 { csr.rows() / 12 } else { 1 } {
		for c := 0; c < csr.cols(); c += if csr.cols() > 12 { csr.cols() / 12 } else { 1 } {
			assert f64_bits_match(sell.get(r, c) or { panic(err) }, csr.get(r, c) or { panic(err) })
		}
	}

	mut y_csr := []f64{len: csr.rows(), init: 0.0}
	mut y_sell := []f64{len: csr.rows(), init: 0.0}
	mut yt_csr := []f64{len: csr.cols(), init: 0.0}
	mut yt_sell := []f64{len: csr.cols(), init: 0.0}
	defer {
		unsafe {
			y_csr.free()
			y_sell.free()
			yt_csr.free()
			yt_sell.free()
		}
	}
	modes := [kernels.FpMode.strict, .approx]
	alphas := [1.0, 2.25, -0.75]
	betas := [0.0, -0.0, 0.5]
	defer {
		unsafe {
			modes.free()
			alphas.free()
			betas.free()
		}
	}
	for mode in modes {
		for idx, alpha in alphas {
			beta := betas[idx]
			cfg := SpMvConfig{
				fp_mode:      mode
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        alpha
				beta:         beta
			}
			for i := 0; i < csr.rows(); i++ {
				y_csr[i] = init_y[i]
				y_sell[i] = init_y[i]
			}
			csr.mul_vec_into(x, mut y_csr, cfg) or { panic(err) }
			sell.mul_vec_into(x, mut y_sell, cfg) or { panic(err) }
			for i := 0; i < csr.rows(); i++ {
				assert f64_bits_match(y_sell[i], y_csr[i])
			}

			for i := 0; i < csr.cols(); i++ {
				yt_csr[i] = init_yt[i]
				yt_sell[i] = init_yt[i]
			}
			csr.mul_trans_vec_into(xt, mut yt_csr, cfg) or { panic(err) }
			sell.mul_trans_vec_into(xt, mut yt_sell, cfg) or { panic(err) }
			for i := 0; i < csr.cols(); i++ {
				assert f64_bits_match(yt_sell[i], yt_csr[i])
			}
		}
	}
}

fn test_law_sell_matrix_spmv_and_transpose_bit_exact_against_csr() {
	mut rng := LcgState{
		v: u64(0x2468ace013579bdf)
	}
	// Non-multiple-of-C shapes, rectangular shapes, empty rows, and heavy-tail power-law skew
	shapes := [
		[1, 1],
		[3, 5],
		[17, 13],
		[37, 29],
		[73, 73],
	]
	cs := [1, 4, 8, 16]
	sigmas := [1, 8, 64]
	defer {
		unsafe {
			for s in shapes {
				s.free()
			}
			shapes.free()
			cs.free()
			sigmas.free()
		}
	}
	for sh in shapes {
		rows := sh[0]
		cols := sh[1]
		mut b := new_sparse_builder(BuilderConfig{
			rows:             rows
			cols:             cols
			max_entries:      rows * cols + 8
			duplicate_policy: .sum
			zero_drop:        .drop_exact_zero
			drop_tol:         0.0
			nan_policy:       .reject
		}) or { panic(err) }
		for r := 0; r < rows; r++ {
			// Inject empty rows and power-law heavy hubs
			if rows > 3 && (r % 7 == 0) {
				continue
			}
			mut deg := 1 + int(rng.next() % u64(if cols < 4 { cols } else { 4 }))
			if r % 11 == 1 {
				deg = cols
			}
			for _ in 0 .. deg {
				c := int(rng.next() % u64(cols))
				val := f64(int(rng.next() % 29) - 14) * 0.3
				b.add(r, c, val) or { panic(err) }
			}
		}
		mut csr := b.build_csr() or { panic(err) }
		b.destroy()

		mut x := []f64{len: cols, init: 0.0}
		mut xt := []f64{len: rows, init: 0.0}
		mut init_y := []f64{len: rows, init: 0.0}
		mut init_yt := []f64{len: cols, init: 0.0}
		for i := 0; i < cols; i++ {
			x[i] = f64(int(rng.next() % 19) - 9) * 0.2
			init_yt[i] = f64(int(rng.next() % 11) - 5) * 0.5
		}
		for i := 0; i < rows; i++ {
			xt[i] = f64(int(rng.next() % 19) - 9) * 0.2
			init_y[i] = f64(int(rng.next() % 11) - 5) * 0.5
		}
		for c_h in cs {
			mut prev_beta := math.inf(1)
			for sig in sigmas {
				verify_sell_matches_csr(&csr, c_h, sig, x, xt, init_y, init_yt)
				if rows == 73 && c_h == 8 && (sig == 1 || sig == 64) {
					mut sm_check := new_sell_from_csr(&csr, strict_sell_config(c_h, sig) or {
						panic(err)
					}) or { panic(err) }
					cur_beta := sm_check.padding_ratio()
					sm_check.destroy()
					if sig == 1 {
						prev_beta = cur_beta
					} else {
						assert cur_beta <= prev_beta
					}
				}
			}
		}
		unsafe {
			x.free()
			xt.free()
			init_y.free()
			init_yt.free()
		}
		csr.destroy()
	}

	// Differential .propagate sweep with NaN, +Inf, -Inf, -0.0, and smallest subnormal
	// in both matrix values and x/dst across C=4,8 and sigma=1,64 (bit-exact vs Csr).
	sub := math.smallest_non_zero_f64
	p_rp := [0, 3, 4, 4, 6, 8, 9]
	p_ci := [0, 1, 2, 1, 0, 2, 1, 2, 0]
	p_va := [1.0, -0.0, sub, 5.0, math.inf(1), math.inf(-1), math.nan(), 2.0, -sub]
	p_x := [math.nan(), 2.0, math.inf(1)]
	p_y0 := [math.inf(-1), -0.0, 3.0, math.nan(), 1.0, sub]
	mut py_csr := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	mut py_sell := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	p_cs := [4, 8]
	p_sigs := [1, 64]
	p_modes := [kernels.FpMode.strict, .approx]
	p_betas := [0.0, -0.0, 0.5]
	defer {
		unsafe {
			p_rp.free()
			p_ci.free()
			p_va.free()
			p_x.free()
			p_y0.free()
			py_csr.free()
			py_sell.free()
			p_cs.free()
			p_sigs.free()
			p_modes.free()
			p_betas.free()
		}
	}
	mut p_csr := new_csr(6, 3, p_rp, p_ci, p_va, .propagate) or { panic(err) }
	defer {
		p_csr.destroy()
	}
	for ch in p_cs {
		for sig in p_sigs {
			mut p_sm := new_sell_from_csr(&p_csr, strict_sell_config(ch, sig) or { panic(err) }) or {
				panic(err)
			}
			for mode in p_modes {
				for beta in p_betas {
					pcfg := SpMvConfig{
						fp_mode:      mode
						nan_policy:   .propagate
						alias_policy: .forbid_overlap
						alpha:        1.5
						beta:         beta
					}
					for i := 0; i < 6; i++ {
						py_csr[i] = p_y0[i]
						py_sell[i] = p_y0[i]
					}
					p_csr.mul_vec_into(p_x, mut py_csr, pcfg) or { panic(err) }
					p_sm.mul_vec_into(p_x, mut py_sell, pcfg) or { panic(err) }
					for i := 0; i < 6; i++ {
						assert f64_bits_match(py_sell[i], py_csr[i])
					}
				}
			}
			p_sm.destroy()
		}
	}
}
