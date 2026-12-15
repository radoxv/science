module sparse

import base.errors
import base.resources
import linalg
import math
import tensor

fn test_sparse_config_validation_and_zero_values() {
	bcfg := BuilderConfig{}
	if _ := bcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_shape
		errors.destroy_error(err)
	}
	scfg := SpMvConfig{}
	if _ := scfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	pcfg := PreconditionerConfig{}
	if _ := pcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_coo := Coo{}
	assert !zero_coo.is_valid()
	assert zero_coo.rows() == 0 && zero_coo.cols() == 0 && zero_coo.nnz() == 0
	zero_coo.destroy()
	zero_coo.destroy()

	mut zero_csr := Csr{}
	assert !zero_csr.is_valid()
	assert zero_csr.rows() == 0 && zero_csr.cols() == 0 && zero_csr.nnz() == 0
	assert zero_csr.density() == 0.0 && zero_csr.size_bytes() == 0
	zero_csr.destroy()
	zero_csr.destroy()

	mut zero_csc := Csc{}
	assert !zero_csc.is_valid()
	zero_csc.destroy()

	mut zero_b := SparseBuilder{}
	assert !zero_b.is_valid()
	zero_b.destroy()

	mut zero_p := Preconditioner{}
	assert !zero_p.is_valid()
	assert zero_p.kind() == .unset && zero_p.dim() == 0 && zero_p.min_pivot() == 0.0
	zero_p.destroy()
}

fn test_builder_normalization_and_atomicity() {
	cfg := BuilderConfig{
		rows:             2
		cols:             2
		max_entries:      4
		duplicate_policy: .sum
		zero_drop:        .drop_below_tol
		drop_tol:         0.01
		nan_policy:       .reject
	}
	mut b := new_sparse_builder(cfg) or { panic(err) }
	defer {
		b.destroy()
	}
	b.add(0, 0, 2.0) or { panic(err) }
	b.add(0, 0, -2.0) or { panic(err) }
	b.add(0, 1, 0.006) or { panic(err) }
	b.add(0, 1, 0.006) or { panic(err) }
	assert b.len() == 4

	// Capacity limit error-atomic
	if _ := b.add(1, 1, 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert b.len() == 4

	// Out-of-bounds and NaN error-atomic on add_triplets
	b.clear()
	assert b.len() == 0
	bad_trips := [
		Triplet{
			row: 0
			col: 0
			val: 1.0
		},
		Triplet{
			row: 2
			col: 0
			val: 1.0
		},
	]
	defer {
		unsafe { bad_trips.free() }
	}
	if _ := b.add_triplets(bad_trips) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
	assert b.len() == 0

	// Re-add interaction entries and build CSR
	trips := [
		Triplet{
			row: 0
			col: 0
			val: 2.0
		},
		Triplet{
			row: 0
			col: 0
			val: -2.0
		},
		Triplet{
			row: 0
			col: 1
			val: 0.006
		},
		Triplet{
			row: 0
			col: 1
			val: 0.006
		},
	]
	defer {
		unsafe { trips.free() }
	}
	b.add_triplets(trips) or { panic(err) }
	mut csr := b.build_csr() or { panic(err) }
	defer {
		csr.destroy()
	}
	assert csr.nnz() == 1
	v00 := csr.get(0, 0) or { panic(err) }
	v01 := csr.get(0, 1) or { panic(err) }
	assert v00 == 0.0
	assert math.abs(v01 - 0.012) < 1e-12

	// Boundary |v| == drop_tol is dropped
	mut coo := b.build_coo() or { panic(err) }
	defer {
		coo.destroy()
	}
	assert coo.has_duplicates()
	if _ := coo.to_csr(.reject, .drop_exact_zero, 0.0, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_entry
		errors.destroy_error(err)
	}
	mut csr_eq := coo.to_csr(.sum, .drop_below_tol, 0.012, .reject) or { panic(err) }
	defer {
		csr_eq.destroy()
	}
	assert csr_eq.nnz() == 0

	// Budgeted builder
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(16)
			hard: resources.finite_limit(16)
		}
		max_active_leases: 4
	}) or { panic(err) }
	defer {
		budget.destroy()
	}
	bcfg := strict_builder_config(2, 2, 10) or { panic(err) }
	if mut _ := new_sparse_builder_with_budget(bcfg, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Budgeted builder success path
	mut big_budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(4096)
			hard: resources.finite_limit(4096)
		}
		max_active_leases: 4
	}) or { panic(err) }
	defer {
		big_budget.destroy()
	}
	mut b_ok := new_sparse_builder_with_budget(bcfg, mut big_budget) or { panic(err) }
	defer {
		b_ok.destroy()
	}
	b_ok.add(0, 0, 5.0) or { panic(err) }
	mut csr_ok := b_ok.build_csr() or { panic(err) }
	defer {
		csr_ok.destroy()
	}
	assert (csr_ok.get(0, 0) or { panic(err) }) == 5.0
}

fn test_zero_nnz_and_structural_validation() {
	rp0 := [0, 0, 0]
	ci0 := []int{}
	v0 := []f64{}
	defer {
		unsafe {
			rp0.free()
			ci0.free()
			v0.free()
		}
	}
	mut z := new_csr(2, 3, rp0, ci0, v0, .reject) or { panic(err) }
	defer {
		z.destroy()
	}
	assert z.nnz() == 0
	assert (z.get(1, 2) or { panic(err) }) == 0.0
	mut zt := z.transpose() or { panic(err) }
	defer {
		zt.destroy()
	}
	assert zt.rows() == 3 && zt.cols() == 2 && zt.nnz() == 0
	mut zcsc := z.to_csc() or { panic(err) }
	defer {
		zcsc.destroy()
	}
	assert zcsc.nnz() == 0

	x := [1.0, 2.0, 3.0]
	mut dst := [math.nan(), -math.nan()]
	defer {
		unsafe {
			x.free()
			dst.free()
		}
	}
	z.mul_vec_into(x, mut dst, strict_spmv_config()) or { panic(err) }
	assert dst[0] == 0.0 && dst[1] == 0.0

	// Structural rejections
	bad_rp := [0, 2, 1]
	bad_ci := [0]
	bad_v := [1.0]
	defer {
		unsafe {
			bad_rp.free()
			bad_ci.free()
			bad_v.free()
		}
	}
	if mut _ := new_csr(2, 2, bad_rp, bad_ci, bad_v, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_structure
		errors.destroy_error(err)
	}

	unsort_rp := [0, 2, 2]
	unsort_ci := [1, 0]
	unsort_v := [1.0, 2.0]
	defer {
		unsafe {
			unsort_rp.free()
			unsort_ci.free()
			unsort_v.free()
		}
	}
	if mut _ := new_csr(2, 2, unsort_rp, unsort_ci, unsort_v, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_structure
		errors.destroy_error(err)
	}

	oob_rp := [0, 1, 1]
	oob_ci := [2]
	oob_v := [1.0]
	defer {
		unsafe {
			oob_rp.free()
			oob_ci.free()
			oob_v.free()
		}
	}
	if mut _ := new_csr(2, 2, oob_rp, oob_ci, oob_v, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
}

fn test_spmv_beta_zero_nan_overlap_and_dense_interop() {
	data := [4.0, 1.0, 0.0, 1.0, 3.0, 0.0]
	dims := [2, 3]
	defer {
		unsafe {
			data.free()
			dims.free()
		}
	}
	shape := tensor.new_shape(dims) or { panic(err) }
	mut dt := tensor.from_slice[f64](data, shape, .row_major) or { panic(err) }
	defer {
		dt.destroy()
	}
	mut a := new_csr_from_dense(dt.as_view() or { panic(err) }, 0.0, .reject) or { panic(err) }
	defer {
		a.destroy()
	}
	assert a.nnz() == 4

	mut diag := [0.0, 0.0]
	defer {
		unsafe { diag.free() }
	}
	a.diagonal_into(mut diag) or { panic(err) }
	assert diag[0] == 4.0 && diag[1] == 3.0

	mut rcols := [0, 0]
	mut rvals := [0.0, 0.0]
	defer {
		unsafe {
			rcols.free()
			rvals.free()
		}
	}
	rcnt := a.copy_row_into(mut rcols, mut rvals, 1) or { panic(err) }
	assert rcnt == 2 && rcols[0] == 0 && rcols[1] == 1 && rvals[0] == 1.0 && rvals[1] == 3.0

	// beta == -0.0 overwrites stale NaN in dst
	x := [1.0, 2.0, 5.0]
	mut dst := [math.nan(), math.inf(1)]
	defer {
		unsafe {
			x.free()
			dst.free()
		}
	}
	neg_zero_cfg := SpMvConfig{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		alpha:        2.0
		beta:         -0.0
	}
	a.mul_vec_into(x, mut dst, neg_zero_cfg) or { panic(err) }
	assert dst[0] == 12.0 && dst[1] == 14.0

	// beta != 0 with NaN in dst fails atomically
	mut dst_nan := [math.nan(), 9.0]
	defer {
		unsafe { dst_nan.free() }
	}
	beta1_cfg := SpMvConfig{
		fp_mode:      .strict
		nan_policy:   .reject
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         1.0
	}
	if _ := a.mul_vec_into(x, mut dst_nan, beta1_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert math.is_nan(dst_nan[0]) && dst_nan[1] == 9.0

	// Overlap denied atomically
	rp2 := [0, 1, 2]
	ci2 := [0, 1]
	v2 := [2.0, 3.0]
	mut buf := [7.0, 8.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			v2.free()
			buf.free()
		}
	}
	mut d2 := new_csr(2, 2, rp2, ci2, v2, .reject) or { panic(err) }
	defer {
		d2.destroy()
	}
	if _ := d2.mul_vec_into(buf, mut buf, strict_spmv_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0] == 7.0 && buf[1] == 8.0

	// Residual L2 & norms
	bvec := [14.0, 24.0]
	defer {
		unsafe { bvec.free() }
	}
	res_nrm := d2.residual_l2(buf, bvec, .reject) or { panic(err) }
	assert res_nrm == 0.0
	assert (d2.norm(.l1, .reject) or { panic(err) }) == 3.0
	assert (d2.norm(.linf, .reject) or { panic(err) }) == 3.0
	assert math.abs((d2.norm(.frobenius, .reject) or { panic(err) }) - math.sqrt(13.0)) < 1e-12
	if _ := d2.norm(linalg.NormKind.l2, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}

fn test_preconditioners_and_singular_pivots() {
	// Tridiagonal SPD 3x3: diag=4, off=-1
	rp := [0, 2, 5, 7]
	ci := [0, 1, 0, 1, 2, 1, 2]
	vals := [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0]
	r := [3.0, 2.0, 3.0]
	mut dst := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp.free()
			ci.free()
			vals.free()
			r.free()
			dst.free()
		}
	}
	mut a := new_csr(3, 3, rp, ci, vals, .reject) or { panic(err) }
	defer {
		a.destroy()
	}

	mut p_jac := new_preconditioner(&a, strict_jacobi_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		p_jac.destroy()
	}
	p_jac.apply_into(r, mut dst, .forbid_overlap) or { panic(err) }
	assert math.abs(dst[0] - 0.75) < 1e-12 && math.abs(dst[1] - 0.5) < 1e-12

	mut p_ssor := new_preconditioner(&a, strict_ssor_config(0.5, 1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		p_ssor.destroy()
	}
	p_ssor.apply_into(r, mut dst, .forbid_overlap) or { panic(err) }
	assert math.is_finite(dst[0]) && math.is_finite(dst[1]) && math.is_finite(dst[2])

	// ILU(0) on tridiagonal is exact LU! Solution of A*x = r is [1, 1, 1]
	mut p_ilu := new_preconditioner(&a, strict_ilu0_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		p_ilu.destroy()
	}
	p_ilu.apply_into(r, mut dst, .forbid_overlap) or { panic(err) }
	assert math.abs(dst[0] - 1.0) < 1e-12
	assert math.abs(dst[1] - 1.0) < 1e-12
	assert math.abs(dst[2] - 1.0) < 1e-12

	// Singular pivots: zero with pivot_tol==0 and missing diagonal
	rp_z := [0, 1]
	ci_z := [0]
	v_z := [0.0]
	defer {
		unsafe {
			rp_z.free()
			ci_z.free()
			v_z.free()
		}
	}
	mut az := new_csr(1, 1, rp_z, ci_z, v_z, .reject) or { panic(err) }
	defer {
		az.destroy()
	}
	if mut _ := new_preconditioner(&az, strict_jacobi_config(0.0) or { panic(err) }) {
		assert false
	} else {
		assert errors.code_of(err) == err_singular_pivot
		errors.destroy_error(err)
	}

	// SSOR: no intermediate overflow on d = 2^1023, r = d, omega = 0.5 -> dst = [0.75]
	d_big := math.ldexp(1.0, 1023)
	rp_big := [0, 1]
	ci_big := [0]
	v_big := [d_big]
	r_big := [d_big]
	mut dst_big := [0.0]
	defer {
		unsafe {
			rp_big.free()
			ci_big.free()
			v_big.free()
			r_big.free()
			dst_big.free()
		}
	}
	mut a_big := new_csr(1, 1, rp_big, ci_big, v_big, .reject) or { panic(err) }
	mut p_big := new_preconditioner(&a_big, strict_ssor_config(0.5, 1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		a_big.destroy()
		p_big.destroy()
	}
	p_big.apply_into(r_big, mut dst_big, .forbid_overlap) or { panic(err) }
	assert dst_big[0] == 0.75

	// SSOR exact 3x3 tridiagonal vector check
	rp_tri := [0, 2, 5, 7]
	ci_tri := [0, 1, 0, 1, 2, 1, 2]
	v_tri := [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0]
	r_tri := [3.0, 2.0, 3.0]
	mut dst_tri := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp_tri.free()
			ci_tri.free()
			v_tri.free()
			r_tri.free()
			dst_tri.free()
		}
	}
	mut a_tri := new_csr(3, 3, rp_tri, ci_tri, v_tri, .reject) or { panic(err) }
	mut p_tri := new_preconditioner(&a_tri, strict_ssor_config(0.5, 1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		a_tri.destroy()
		p_tri.destroy()
	}
	p_tri.apply_into(r_tri, mut dst_tri, .forbid_overlap) or { panic(err) }
	assert math.abs(dst_tri[0] - 0.6278228759765625) < 1e-15
	assert math.abs(dst_tri[1] - 0.5225830078125) < 1e-15
	assert math.abs(dst_tri[2] - 0.6181640625) < 1e-15
}

fn test_coo_counting_prefix_sum_edge_cases() {
	// 1. nnz == 0 on rectangular 3x5 (CSR and CSC)
	empty_r := []int{}
	empty_c := []int{}
	empty_v := []f64{}
	defer {
		unsafe {
			empty_r.free()
			empty_c.free()
			empty_v.free()
		}
	}
	mut c0 := new_coo(3, 5, empty_r, empty_c, empty_v, .reject) or { panic(err) }
	defer {
		c0.destroy()
	}
	assert !c0.has_duplicates()
	mut z_csr := c0.to_csr(.sum, .drop_exact_zero, 0.0, .reject) or { panic(err) }
	mut z_csc := c0.to_csc(.sum, .drop_exact_zero, 0.0, .reject) or { panic(err) }
	defer {
		z_csr.destroy()
		z_csc.destroy()
	}
	assert z_csr.rows() == 3 && z_csr.cols() == 5 && z_csr.nnz() == 0
	assert z_csc.rows() == 3 && z_csc.cols() == 5 && z_csc.nnz() == 0

	// 2. Dense single row (> 32 entries to exercise ping-pong merge sort: odd & even passes)
	// with leading/middle/trailing empty rows and duplicates verifying last-wins stability
	mut dr := []int{cap: 150}
	mut dc := []int{cap: 150}
	mut dv := []f64{cap: 150}
	defer {
		unsafe {
			dr.free()
			dc.free()
			dv.free()
		}
	}
	// Row 2 gets 70 reversed columns + duplicate column 10 appearing 3 times (last wins = 99.5)
	for i := 0; i < 70; i++ {
		dr << 2
		dc << (69 - i)
		dv << f64(i + 1)
	}
	dr << 2
	dc << 10
	dv << -50.0
	dr << 2
	dc << 10
	dv << 99.5
	// Row 4 gets 40 already-sorted columns (fast path) + -0.0 entry
	for i := 0; i < 40; i++ {
		dr << 4
		dc << i
		dv << if i == 5 { -0.0 } else { f64(i + 1) }
	}
	mut c_dense := new_coo(6, 80, dr, dc, dv, .reject) or { panic(err) }
	defer {
		c_dense.destroy()
	}
	assert c_dense.has_duplicates()
	mut csr_rep := c_dense.to_csr(.replace, .keep, 0.0, .reject) or { panic(err) }
	defer {
		csr_rep.destroy()
	}
	assert csr_rep.nnz() == 110
	assert (csr_rep.get(2, 10) or { panic(err) }) == 99.5
	// -0.0 sign bit preserved under .keep
	neg0_val := csr_rep.get(4, 5) or { panic(err) }
	assert math.f64_bits(neg0_val) == math.f64_bits(-0.0)
	// Leading/middle/trailing empty rows 0, 1, 3, 5
	mut rcols := []int{len: 80}
	mut rvals := []f64{len: 80}
	defer {
		unsafe {
			rcols.free()
			rvals.free()
		}
	}
	assert (csr_rep.copy_row_into(mut rcols, mut rvals, 0) or { panic(err) }) == 0
	assert (csr_rep.copy_row_into(mut rcols, mut rvals, 1) or { panic(err) }) == 0
	assert (csr_rep.copy_row_into(mut rcols, mut rvals, 3) or { panic(err) }) == 0
	assert (csr_rep.copy_row_into(mut rcols, mut rvals, 5) or { panic(err) }) == 0

	// 3. All entries canceled / dropped -> nnz == 0
	cr := [1, 1, 0]
	cc := [2, 2, 0]
	cv := [3.5, -3.5, -0.0]
	defer {
		unsafe {
			cr.free()
			cc.free()
			cv.free()
		}
	}
	mut c_all_drop := new_coo(3, 4, cr, cc, cv, .reject) or { panic(err) }
	defer {
		c_all_drop.destroy()
	}
	mut csr_all_drop := c_all_drop.to_csr(.sum, .drop_exact_zero, 0.0, .reject) or { panic(err) }
	mut csc_all_drop := c_all_drop.to_csc(.sum, .drop_exact_zero, 0.0, .reject) or { panic(err) }
	defer {
		csr_all_drop.destroy()
		csc_all_drop.destroy()
	}
	assert csr_all_drop.nnz() == 0 && csc_all_drop.nnz() == 0

	// 4. NaN/Inf in Coo (built with .propagate) fails closed atomically under .reject
	nr := [0, 1]
	nc := [1, 0]
	nv := [1.0, math.nan()]
	defer {
		unsafe {
			nr.free()
			nc.free()
			nv.free()
		}
	}
	mut c_nan := new_coo(2, 2, nr, nc, nv, .propagate) or { panic(err) }
	defer {
		c_nan.destroy()
	}
	if mut _ := c_nan.to_csr(.sum, .drop_exact_zero, 0.0, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if mut _ := c_nan.to_csc(.sum, .drop_exact_zero, 0.0, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	// Original Coo remains intact
	assert c_nan.is_valid() && c_nan.nnz() == 2

	// 5. Hypersparse & max_int row-dimension has_duplicates() regression (O(nnz) space)
	hr_dup := [1, 0, 1]
	hr_uniq := [1, 0, 2]
	hc := [0, 0, 0]
	hv := [1.0, 2.0, 3.0]
	defer {
		unsafe {
			hr_dup.free()
			hr_uniq.free()
			hc.free()
			hv.free()
		}
	}
	mut c_max_dup := new_coo(max_int, 2, hr_dup, hc, hv, .reject) or { panic(err) }
	mut c_max_uniq := new_coo(max_int, 2, hr_uniq, hc, hv, .reject) or { panic(err) }
	mut c_huge_dup := new_coo(500_000_000, 500_000_000, hr_dup, hc, hv, .reject) or { panic(err) }
	mut c_huge_uniq := new_coo(500_000_000, 500_000_000, hr_uniq, hc, hv, .reject) or { panic(err) }
	defer {
		c_max_dup.destroy()
		c_max_uniq.destroy()
		c_huge_dup.destroy()
		c_huge_uniq.destroy()
	}
	assert c_max_dup.has_duplicates()
	assert !c_max_uniq.has_duplicates()
	assert c_huge_dup.has_duplicates()
	assert !c_huge_uniq.has_duplicates()
}
