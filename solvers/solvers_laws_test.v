module solvers

import base.context as bctx
import kernels.random
import linalg
import math
import science.sparse
import tensor

fn law_rhs_exp_decay(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -y[0]
}

fn law_rhs_harmonic(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = y[1]
	dydt[1] = -y[0]
}

fn law_rhs_stiff(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -1000.0 * y[0]
}

fn law_poisson_sin_rhs(x f64, user_data voidptr) !f64 {
	_ = user_data
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn law_constrained_obj(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	// min 0.5*((x0-3)^2 + (x1-1)^2) s.t. x0 + x1 - 2 == 0 -> x* = (2, 0)
	grad_f[0] = x[0] - 3.0
	grad_f[1] = x[1] - 1.0
	c_vals[0] = x[0] + x[1] - 2.0
	c_jac[0] = 1.0
	c_jac[1] = 1.0
	return 0.5 * ((x[0] - 3.0) * (x[0] - 3.0) + (x[1] - 1.0) * (x[1] - 1.0))
}

fn test_solvers_error_code_range() {
	assert err_invalid_policy >= 231000 && err_singular_system <= 231499
}

fn test_law_linear_solvers_match_dense_oracle() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	mut rng := random.seeded(random.seed_from_u64(20261213), .xoshiro256ss_v1) or { panic(err) }
	n := 6
	mut b := []f64{len: n, init: 0.0}
	mut x_cg := []f64{len: n, init: 0.0}
	mut x_bi := []f64{len: n, init: 0.0}
	mut x_gm := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			b.free()
			x_cg.free()
			x_bi.free()
			x_gm.free()
		}
	}
	// Build random diagonally dominant SPD matrix A = M + M^T + 10*I
	mut sb := sparse.new_sparse_builder(sparse.strict_builder_config(n, n, n * n) or { panic(err) }) or {
		panic(err)
	}
	defer {
		sb.destroy()
	}
	mut a_data := []f64{len: n * n, init: 0.0}
	defer {
		unsafe { a_data.free() }
	}
	for i := 0; i < n; i++ {
		sb.add(i, i, 10.0) or { panic(err) }
		a_data[i * n + i] = 10.0
		b[i] = rng.uniform_f64(-5.0, 5.0) or { panic(err) }
		for j := i + 1; j < n; j++ {
			v := rng.uniform_f64(-0.8, 0.8) or { panic(err) }
			sb.add(i, j, v) or { panic(err) }
			sb.add(j, i, v) or { panic(err) }
			a_data[i * n + j] = v
			a_data[j * n + i] = v
		}
	}
	mut a_csr := sb.build_csr() or { panic(err) }
	defer {
		a_csr.destroy()
	}

	// Independent dense Cholesky oracle via linalg.solve from triplet values
	a_dims := [n, n]
	defer {
		unsafe { a_dims.free() }
	}
	a_shape := tensor.new_shape(a_dims) or { panic(err) }
	mut a_dense := tensor.from_slice[f64](a_data, a_shape, .row_major) or { panic(err) }
	defer {
		a_dense.destroy()
	}
	v_dims := [n]
	defer {
		unsafe { v_dims.free() }
	}
	v_shape := tensor.new_shape(v_dims) or { panic(err) }
	mut b_ten := tensor.from_slice[f64](b, v_shape, .row_major) or { panic(err) }
	mut x_ref_ten := tensor.zeros[f64](v_shape, .row_major) or { panic(err) }
	defer {
		b_ten.destroy()
		x_ref_ten.destroy()
	}
	a_view := a_dense.as_view() or { panic(err) }
	b_view := b_ten.as_view() or { panic(err) }
	mut x_ref_mv := x_ref_ten.as_mut_view() or { panic(err) }
	linalg.solve_into(a_view, b_view, mut x_ref_mv, .cholesky, linalg.strict_factor_config()) or {
		panic(err)
	}
	x_ref_view := x_ref_ten.as_view() or { panic(err) }

	tol := Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}
	rep_cg := solve_linear_into(&bg, &a_csr, b, mut x_cg, strict_cg_config(100, tol) or {
		panic(err)
	}) or { panic(err) }
	rep_bi := solve_linear_into(&bg, &a_csr, b, mut x_bi, strict_bicgstab_config(100, tol) or {
		panic(err)
	}) or { panic(err) }
	rep_gm := solve_linear_into(&bg, &a_csr, b, mut x_gm, strict_gmres_config(100, 4,
		tol) or { panic(err) }) or { panic(err) }
	assert rep_cg.status == .converged
	assert rep_bi.status == .converged
	assert rep_gm.status == .converged

	for i := 0; i < n; i++ {
		xr := x_ref_view.at_1d(i64(i)) or { panic(err) }
		assert math.abs(x_cg[i] - xr) < 1e-10
		assert math.abs(x_bi[i] - xr) < 1e-10
		assert math.abs(x_gm[i] - xr) < 1e-10
	}
}

fn test_law_ode_rk4_order_rk45_energy_and_stiff_euler() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	y0 := [1.0]
	mut y_out := [0.0]
	defer {
		unsafe {
			y0.free()
			y_out.free()
		}
	}
	mut prob := new_ode_problem(0.0, 1.0, .seconds, y0, law_rhs_exp_decay, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob.destroy()
	}
	exact := math.exp(-1.0)
	ig_h := new_integrator(strict_rk4_config(0.1, 100) or { panic(err) }) or { panic(err) }
	ig_h2 := new_integrator(strict_rk4_config(0.05, 100) or { panic(err) }) or { panic(err) }
	mut s1 := ig_h.solve(&bg, &prob) or { panic(err) }
	mut s2 := ig_h2.solve(&bg, &prob) or { panic(err) }
	defer {
		s1.destroy()
		s2.destroy()
	}
	s1.copy_final_state_into(mut y_out) or { panic(err) }
	err1 := math.abs(y_out[0] - exact)
	s2.copy_final_state_into(mut y_out) or { panic(err) }
	err2 := math.abs(y_out[0] - exact)
	ratio := err1 / err2
	assert ratio > 14.0 && ratio < 18.0

	// RK45 harmonic energy conservation: y0^2 + y1^2 == 1
	y0_h := [1.0, 0.0]
	mut yh := [0.0, 0.0]
	defer {
		unsafe {
			y0_h.free()
			yh.free()
		}
	}
	mut prob_h := new_ode_problem(0.0, 10.0, .dimensionless, y0_h, law_rhs_harmonic, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob_h.destroy()
	}
	ig_45 := new_integrator(strict_rk45_config(0.1, 1e-7, 0.5, 5000, Tolerance{
		abs_tol: 1e-10
		rel_tol: 1e-10
	}) or { panic(err) }) or { panic(err) }
	mut s45 := ig_45.solve(&bg, &prob_h) or { panic(err) }
	defer {
		s45.destroy()
	}
	assert s45.report().status == .converged
	s45.copy_final_state_into(mut yh) or { panic(err) }
	energy := yh[0] * yh[0] + yh[1] * yh[1]
	assert math.abs(energy - 1.0) < 1e-7

	// Stiff decay y' = -1000 y with h = 0.05
	mut prob_s := new_ode_problem(0.0, 0.1, .seconds, y0, law_rhs_stiff, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob_s.destroy()
	}
	ig_ie := new_integrator(strict_implicit_euler_config(0.05, 100, Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}) or { panic(err) }) or { panic(err) }
	mut sie := ig_ie.solve(&bg, &prob_s) or { panic(err) }
	defer {
		sie.destroy()
	}
	assert sie.report().status == .converged
	sie.copy_final_state_into(mut y_out) or { panic(err) }
	assert math.abs(y_out[0] - 1.0 / 2601.0) < 1e-10
}

fn poisson_max_err(ctx &bctx.Context, n int) f64 {
	prob := Poisson1dProblem{
		x0:             0.0
		x1:             1.0
		u_left:         0.0
		u_right:        0.0
		interior_nodes: n
		rhs:            law_poisson_sin_rhs
		user_data:      unsafe { nil }
	}
	cfg := strict_cg_config(500, Tolerance{ abs_tol: 1e-13, rel_tol: 1e-13 }) or { panic(err) }
	mut sol := solve_poisson_1d(ctx, prob, cfg) or { panic(err) }
	defer {
		sol.destroy()
	}
	assert sol.report().status == .converged
	m := sol.node_count()
	mut xs := []f64{len: m, init: 0.0}
	mut us := []f64{len: m, init: 0.0}
	defer {
		unsafe {
			xs.free()
			us.free()
		}
	}
	sol.copy_values_into(mut xs, mut us) or { panic(err) }
	mut max_e := 0.0
	for i := 0; i < m; i++ {
		e := math.abs(us[i] - math.sin(math.pi * xs[i]))
		if e > max_e {
			max_e = e
		}
	}
	return max_e
}

fn test_law_poisson_1d_second_order_convergence() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	e1 := poisson_max_err(&bg, 15)
	e2 := poisson_max_err(&bg, 31)
	ratio := e1 / e2
	assert ratio > 3.8 && ratio < 4.2
}

fn test_law_constrained_kkt_optimality() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	lo := [-10.0, -10.0]
	hi := [10.0, 10.0]
	rels := [ConstraintRelation.eq]
	x0 := [0.0, 0.0]
	mut xp := [0.0, 0.0]
	mut lam := [0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels.free()
			x0.free()
			xp.free()
			lam.free()
		}
	}
	mut prob := new_constrained_problem(lo, hi, rels, law_constrained_obj, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob.destroy()
	}
	cfg := strict_constrained_config(20, Tolerance{ abs_tol: 1e-7, rel_tol: 1e-7 }) or {
		panic(err)
	}
	mut sol := solve_constrained(&bg, &prob, x0, cfg) or { panic(err) }
	defer {
		sol.destroy()
	}
	assert sol.report().status == .converged
	sol.copy_primal_into(mut xp) or { panic(err) }
	sol.copy_multipliers_into(mut lam) or { panic(err) }
	assert math.abs(xp[0] - 2.0) < 1e-5
	assert math.abs(xp[1]) < 1e-5
	assert math.abs(lam[0] - 1.0) < 1e-4
}
