module sparse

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
