module solvers

import base.context as bctx
import base.errors
import math
import science.sparse

fn helper_rhs_exp_decay(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -y[0]
}

fn helper_rhs_stiff_decay(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -1000.0 * y[0]
}

fn helper_rhs_harmonic(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = y[1]
	dydt[1] = -y[0]
}

fn helper_rhs_failing(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = dydt
	_ = user_data
	return errors.new_literal(999, .unavailable, 'boom')
}

fn helper_poisson_zero_rhs(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return 0.0
}

fn helper_poisson_failing_rhs(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return errors.new_literal(999, .unavailable, 'boom')
}

fn helper_constrained_quad_eq(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	d0 := x[0] - 2.0
	d1 := x[1] - 2.0
	grad_f[0] = 2.0 * d0
	grad_f[1] = 2.0 * d1
	c_vals[0] = x[0] + x[1] - 2.0
	c_jac[0] = 1.0
	c_jac[1] = 1.0
	return d0 * d0 + d1 * d1
}

fn helper_constrained_ineq(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	// min (x0 - 3)^2 + (x1 - 3)^2 s.t. x0 + x1 - 2 <= 0 -> active at (1, 1)
	d0 := x[0] - 3.0
	d1 := x[1] - 3.0
	grad_f[0] = 2.0 * d0
	grad_f[1] = 2.0 * d1
	c_vals[0] = x[0] + x[1] - 2.0
	c_jac[0] = 1.0
	c_jac[1] = 1.0
	return d0 * d0 + d1 * d1
}

fn helper_constrained_failing_eval(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = x
	_ = grad_f
	_ = c_vals
	_ = c_jac
	_ = user_data
	return errors.new_literal(999, .unavailable, 'boom')
}

fn helper_fixed_clock_200(user_data voidptr) u64 {
	_ = user_data
	return 200
}

fn test_solvers_config_validation_and_zero_values() {
	tol := Tolerance{}
	if _ := tol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_tolerance
		errors.destroy_error(err)
	}
	lcfg := LinearSolveConfig{}
	if _ := lcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	icfg := IntegratorConfig{}
	if _ := icfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	ccfg := ConstrainedConfig{}
	if _ := ccfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	uninit_ls := LinearSolver{}
	assert !uninit_ls.is_valid()
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	rp := [0, 1]
	ci := [0]
	vals := [1.0]
	b := [1.0]
	mut dst := [0.0]
	defer {
		unsafe {
			rp.free()
			ci.free()
			vals.free()
			b.free()
			dst.free()
		}
	}
	mut a := sparse.new_csr(1, 1, rp, ci, vals, .reject) or { panic(err) }
	defer {
		a.destroy()
	}
	if _ := uninit_ls.solve_into(&bg, &a, b, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := a.mul_vec_into(dst, mut dst, sparse.strict_spmv_config()) {
		assert false
	} else {
		assert errors.code_of(err) == sparse.err_overlap_denied
		errors.destroy_error(err)
	}
	if _ := uninit_ls.solve_into(&bg, &a, dst, mut dst) {
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn test_linear_cg_bicgstab_gmres_and_rollback() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	// SPD 2x2: [[4, 1], [1, 3]] * [1, 2] = [6, 7]
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [4.0, 1.0, 1.0, 3.0]
	b2 := [6.0, 7.0]
	mut dst2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			dst2.free()
		}
	}
	mut a_spd := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a_spd.destroy()
	}
	cg_cfg := strict_cg_config(50, Tolerance{ abs_tol: 1e-12, rel_tol: 1e-12 }) or { panic(err) }
	rep_cg := solve_linear_into(&bg, &a_spd, b2, mut dst2, cg_cfg) or { panic(err) }
	assert rep_cg.status == .converged
	assert rep_cg.has_solution()
	assert math.abs(dst2[0] - 1.0) < 1e-11
	assert math.abs(dst2[1] - 2.0) < 1e-11

	// Overlap denied on linear solver
	solver_cg := new_linear_solver(cg_cfg) or { panic(err) }
	if _ := solver_cg.solve_into(&bg, &a_spd, dst2, mut dst2) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}

	// Indefinite matrix -> .not_spd without mutating dst
	va_indef := [1.0, 0.0, 0.0, -2.0]
	defer {
		unsafe { va_indef.free() }
	}
	mut a_indef := sparse.new_csr(2, 2, rp2, ci2, va_indef, .reject) or { panic(err) }
	defer {
		a_indef.destroy()
	}
	dst2[0] = 5.0
	dst2[1] = -7.0
	rep_indef := solver_cg.solve_into(&bg, &a_indef, b2, mut dst2) or { panic(err) }
	assert rep_indef.status == .not_spd
	assert !rep_indef.has_solution()
	assert dst2[0] == 5.0 && dst2[1] == -7.0

	// max_iterations with .from_dst preserves dst bit-for-bit
	cap_cfg := LinearSolveConfig{
		method:             .cg
		max_iters:          1
		restart_dim:        0
		tol:                Tolerance{
			abs_tol: 1e-15
			rel_tol: 1e-15
		}
		fp_mode:            .strict
		nan_policy:         .reject
		alias_policy:       .forbid_overlap
		initial_guess_mode: .from_dst
	}
	cap_solver := new_linear_solver(cap_cfg) or { panic(err) }
	rep_cap := cap_solver.solve_into(&bg, &a_spd, b2, mut dst2) or { panic(err) }
	assert rep_cap.status == .max_iterations
	assert dst2[0] == 5.0 && dst2[1] == -7.0

	// Nonsymmetric BiCGSTAB: [[3, 1], [0, 2]] * [1, 2] = [5, 4]
	rp_ns := [0, 2, 3]
	ci_ns := [0, 1, 1]
	va_ns := [3.0, 1.0, 2.0]
	b_ns := [5.0, 4.0]
	defer {
		unsafe {
			rp_ns.free()
			ci_ns.free()
			va_ns.free()
			b_ns.free()
		}
	}
	mut a_ns := sparse.new_csr(2, 2, rp_ns, ci_ns, va_ns, .reject) or { panic(err) }
	defer {
		a_ns.destroy()
	}
	bicg_cfg := strict_bicgstab_config(50, Tolerance{ abs_tol: 1e-12, rel_tol: 1e-12 }) or {
		panic(err)
	}
	rep_bicg := solve_linear_into(&bg, &a_ns, b_ns, mut dst2, bicg_cfg) or { panic(err) }
	assert rep_bicg.status == .converged
	assert math.abs(dst2[0] - 1.0) < 1e-11
	assert math.abs(dst2[1] - 2.0) < 1e-11

	// Restarted preconditioned GMRES(2) on 3x3 tridiagonal
	rp3 := [0, 2, 5, 7]
	ci3 := [0, 1, 0, 1, 2, 1, 2]
	va3 := [4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0]
	b3 := [3.0, 2.0, 3.0]
	mut dst3 := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp3.free()
			ci3.free()
			va3.free()
			b3.free()
			dst3.free()
		}
	}
	mut a3 := sparse.new_csr(3, 3, rp3, ci3, va3, .reject) or { panic(err) }
	mut p3 := sparse.new_preconditioner(&a3, sparse.strict_ilu0_config(1e-12) or { panic(err) }) or {
		panic(err)
	}
	defer {
		a3.destroy()
		p3.destroy()
	}
	gmres_cfg := strict_gmres_config(20, 2, Tolerance{ abs_tol: 1e-12, rel_tol: 1e-12 }) or {
		panic(err)
	}
	gmres_solver := new_linear_solver(gmres_cfg) or { panic(err) }
	rep_g := gmres_solver.solve_preconditioned_into(&bg, &a3, &p3, b3, mut dst3) or { panic(err) }
	assert rep_g.status == .converged
	assert math.abs(dst3[0] - 1.0) < 1e-11
	assert math.abs(dst3[1] - 1.0) < 1e-11
	assert math.abs(dst3[2] - 1.0) < 1e-11
}

fn test_ode_rk4_rk45_implicit_and_errors() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	y0 := [1.0]
	mut dst := [0.0]
	defer {
		unsafe {
			y0.free()
			dst.free()
		}
	}

	// Backward t_end <= t0 rejected
	if mut _ := new_ode_problem(1.0, 0.5, .seconds, y0, helper_rhs_exp_decay, unsafe { nil }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_problem
		errors.destroy_error(err)
	}
	// Nil rhs rejected
	if mut _ := new_ode_problem(0.0, 1.0, .seconds, y0, unsafe { nil }, unsafe { nil }) {
		assert false
	} else {
		assert errors.code_of(err) == err_nil_callback
		errors.destroy_error(err)
	}

	// RK4 clipped final step with trajectory
	mut prob := new_ode_problem(0.0, 0.375, .seconds, y0, helper_rhs_exp_decay, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob.destroy()
	}
	rk4_cfg := IntegratorConfig{
		method:            .rk4
		initial_step:      0.2
		min_step:          0.2
		max_step:          0.2
		max_steps:         100
		tol:               Tolerance{}
		record_trajectory: true
		max_saved_points:  16
		nan_policy:        .reject
	}
	ig_rk4 := new_integrator(rk4_cfg) or { panic(err) }
	mut sol_rk4 := ig_rk4.solve(&bg, &prob) or { panic(err) }
	defer {
		sol_rk4.destroy()
	}
	assert sol_rk4.report().status == .converged
	assert sol_rk4.report().accepted_steps == 2
	assert math.abs(sol_rk4.report().final_time - 0.375) < 1e-15
	assert sol_rk4.point_count() == 3
	sol_rk4.copy_final_state_into(mut dst) or { panic(err) }
	assert math.abs(dst[0] - math.exp(-0.375)) < 1e-5

	// RK45 adaptive harmonic oscillator
	y0_h := [1.0, 0.0]
	mut dst_h := [0.0, 0.0]
	defer {
		unsafe {
			y0_h.free()
			dst_h.free()
		}
	}
	mut prob_h := new_ode_problem(0.0, 2.0 * math.pi, .dimensionless, y0_h, helper_rhs_harmonic,
		unsafe { nil }) or { panic(err) }
	defer {
		prob_h.destroy()
	}
	rk45_cfg := strict_rk45_config(0.1, 1e-6, 0.5, 5000, Tolerance{
		abs_tol: 1e-9
		rel_tol: 1e-9
	}) or { panic(err) }
	ig_rk45 := new_integrator(rk45_cfg) or { panic(err) }
	mut sol_rk45 := ig_rk45.solve(&bg, &prob_h) or { panic(err) }
	defer {
		sol_rk45.destroy()
	}
	assert sol_rk45.report().status == .converged
	sol_rk45.copy_final_state_into(mut dst_h) or { panic(err) }
	assert math.abs(dst_h[0] - 1.0) < 1e-6
	assert math.abs(dst_h[1]) < 1e-6

	// Implicit Euler stiff decay y' = -1000 y
	mut prob_s := new_ode_problem(0.0, 0.1, .seconds, y0, helper_rhs_stiff_decay, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob_s.destroy()
	}
	ie_cfg := strict_implicit_euler_config(0.05, 100, Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}) or { panic(err) }
	ig_ie := new_integrator(ie_cfg) or { panic(err) }
	mut sol_ie := ig_ie.solve(&bg, &prob_s) or { panic(err) }
	defer {
		sol_ie.destroy()
	}
	assert sol_ie.report().status == .converged
	assert sol_ie.report().accepted_steps == 2
	sol_ie.copy_final_state_into(mut dst) or { panic(err) }
	expected_stiff := 1.0 / (51.0 * 51.0)
	assert math.abs(dst[0] - expected_stiff) < 1e-10

	// Failing callback mapped to err_callback_failed
	mut prob_fail := new_ode_problem(0.0, 1.0, .seconds, y0, helper_rhs_failing, unsafe { nil }) or {
		panic(err)
	}
	defer {
		prob_fail.destroy()
	}
	if mut _ := ig_rk4.solve(&bg, &prob_fail) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}

	// Non-converged solution rejects copy_final_state_into with err_no_solution
	rk4_cap := strict_rk4_config(0.01, 1) or { panic(err) }
	ig_cap := new_integrator(rk4_cap) or { panic(err) }
	mut sol_cap := ig_cap.solve(&bg, &prob) or { panic(err) }
	defer {
		sol_cap.destroy()
	}
	assert sol_cap.report().status == .max_steps
	if _ := sol_cap.copy_final_state_into(mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_no_solution
		errors.destroy_error(err)
	}
}

fn test_poisson_1d_and_constrained_and_context() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	// Poisson 1D N=1, [0, 2], u_left=2, u_right=4, f=0 -> [2, 3, 4]
	prob_p := Poisson1dProblem{
		x0:             0.0
		x1:             2.0
		u_left:         2.0
		u_right:        4.0
		interior_nodes: 1
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	cg_cfg := strict_cg_config(50, Tolerance{ abs_tol: 1e-12, rel_tol: 1e-12 }) or { panic(err) }
	mut sol_p := solve_poisson_1d(&bg, prob_p, cg_cfg) or { panic(err) }
	defer {
		sol_p.destroy()
	}
	assert sol_p.report().status == .converged
	assert sol_p.node_count() == 3
	mut xs := [0.0, 0.0, 0.0]
	mut us := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			xs.free()
			us.free()
		}
	}
	sol_p.copy_values_into(mut xs, mut us) or { panic(err) }
	assert math.abs(us[0] - 2.0) < 1e-12
	assert math.abs(us[1] - 3.0) < 1e-12
	assert math.abs(us[2] - 4.0) < 1e-12

	// Overflow validation
	prob_ovf := Poisson1dProblem{
		x0:             0.0
		x1:             1.0
		u_left:         0.0
		u_right:        0.0
		interior_nodes: max_int
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	if _ := prob_ovf.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Failing RHS callback mapped to err_callback_failed
	prob_fail := Poisson1dProblem{
		x0:             0.0
		x1:             1.0
		u_left:         0.0
		u_right:        0.0
		interior_nodes: 2
		rhs:            helper_poisson_failing_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_fail := [0.0, 0.0]
	defer {
		unsafe { rhs_fail.free() }
	}
	if mut _ := assemble_poisson_1d_into(prob_fail, mut rhs_fail) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}

	// Constrained equality + inequality
	lo := [-10.0, -10.0]
	hi := [10.0, 10.0]
	rels_eq := [ConstraintRelation.eq]
	rels_le := [ConstraintRelation.le]
	x0 := [0.0, 0.0]
	mut xp := [0.0, 0.0]
	mut lam := [0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels_eq.free()
			rels_le.free()
			x0.free()
			xp.free()
			lam.free()
		}
	}
	mut cprob := new_constrained_problem(lo, hi, rels_eq, helper_constrained_quad_eq,
		unsafe { nil }) or { panic(err) }
	defer {
		cprob.destroy()
	}
	ccfg := strict_constrained_config(20, Tolerance{ abs_tol: 1e-7, rel_tol: 1e-7 }) or {
		panic(err)
	}
	mut csol := solve_constrained(&bg, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol.destroy()
	}
	assert csol.report().status == .converged
	csol.copy_primal_into(mut xp) or { panic(err) }
	csol.copy_multipliers_into(mut lam) or { panic(err) }
	assert math.abs(xp[0] - 1.0) < 1e-5
	assert math.abs(xp[1] - 1.0) < 1e-5
	assert math.abs(lam[0] - 2.0) < 1e-4

	mut cprob_le := new_constrained_problem(lo, hi, rels_le, helper_constrained_ineq,
		unsafe { nil }) or { panic(err) }
	defer {
		cprob_le.destroy()
	}
	mut csol_le := solve_constrained(&bg, &cprob_le, x0, ccfg) or { panic(err) }
	defer {
		csol_le.destroy()
	}
	assert csol_le.report().status == .converged
	csol_le.copy_primal_into(mut xp) or { panic(err) }
	assert math.abs(xp[0] - 1.0) < 1e-5
	assert math.abs(xp[1] - 1.0) < 1e-5

	// Failing constrained callback -> err_callback_failed
	mut cprob_f := new_constrained_problem(lo, hi, rels_eq, helper_constrained_failing_eval,
		unsafe { nil }) or { panic(err) }
	defer {
		cprob_f.destroy()
	}
	if mut _ := solve_constrained(&bg, &cprob_f, x0, ccfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}

	// Cooperative cancellation & deadline_exceeded
	mut cctx, mut cancel := bctx.with_cancel_bounded(mut bg, 4, 4) or { panic(err) }
	defer {
		cctx.destroy()
		cancel.close()
	}
	cancel.cancel()
	mut csol_can := solve_constrained(&cctx, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol_can.destroy()
	}
	assert csol_can.report().status == .canceled

	clk := bctx.new_monotonic_source(helper_fixed_clock_200, unsafe { nil }, 1) or { panic(err) }
	mut clk_bg := bctx.background_with_clock(clk) or { panic(err) }
	defer {
		clk_bg.destroy()
	}
	mut dctx, mut dcancel := bctx.with_deadline_bounded(mut clk_bg, 100, 4, 4) or { panic(err) }
	defer {
		dctx.destroy()
		dcancel.close()
	}
	mut csol_dl := solve_constrained(&dctx, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol_dl.destroy()
	}
	assert csol_dl.report().status == .deadline_exceeded
}

fn helper_rhs_zero(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = 0.0
}

fn helper_constrained_nan_cons(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	grad_f[0] = 0.0
	c_vals[0] = math.nan()
	c_jac[0] = 1.0
	return 0.0
}

fn test_regression_gmres_bicgstab_extreme_scales_and_restart_clamp() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// GMRES restart_dim > n (1_500_000_000 on 2x2) clamps to n = 2 and converges cleanly
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [4.0, 1.0, 1.0, 3.0]
	b2 := [1.0, 2.0]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	tol := Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}
	rep_clamp := solve_linear_into(&bg, &a2, b2, mut x2, strict_gmres_config(10, 1_500_000_000,
		tol) or { panic(err) }) or { panic(err) }
	assert rep_clamp.status == .converged
	assert math.abs(x2[0] - 1.0 / 11.0) < 1e-10
	assert math.abs(x2[1] - 7.0 / 11.0) < 1e-10

	// GMRES on 1x1 A = [2^-1000], b = [1.0] -> x[0] == 2^1000
	rp1 := [0, 1]
	ci1 := [0]
	va1 := [math.ldexp(1.0, -1000)]
	b1 := [1.0]
	mut x1 := [0.0]
	defer {
		unsafe {
			rp1.free()
			ci1.free()
			va1.free()
			b1.free()
			x1.free()
		}
	}
	mut a1 := sparse.new_csr(1, 1, rp1, ci1, va1, .reject) or { panic(err) }
	defer {
		a1.destroy()
	}
	rep_gm1 := solve_linear_into(&bg, &a1, b1, mut x1, strict_gmres_config(10, 1, tol) or {
		panic(err)
	}) or { panic(err) }
	assert rep_gm1.status == .converged
	assert x1[0] == math.ldexp(1.0, 1000)

	// BiCGSTAB on 1x1 A = [1.0], b = [2^-500] with abs_tol = 0.0, rel_tol = 1e-12
	va_id := [1.0]
	b_tiny := [math.ldexp(1.0, -500)]
	mut x_tiny := [0.0]
	defer {
		unsafe {
			va_id.free()
			b_tiny.free()
			x_tiny.free()
		}
	}
	mut a_id := sparse.new_csr(1, 1, rp1, ci1, va_id, .reject) or { panic(err) }
	defer {
		a_id.destroy()
	}
	tol_rel := Tolerance{
		abs_tol: 0.0
		rel_tol: 1e-12
	}
	rep_bi := solve_linear_into(&bg, &a_id, b_tiny, mut x_tiny, strict_bicgstab_config(10,
		tol_rel) or { panic(err) }) or { panic(err) }
	assert rep_bi.status == .converged
	assert x_tiny[0] == math.ldexp(1.0, -500)
}

fn test_regression_rk45_zero_state_poisson_scale_and_constrained_nan() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// RK45 on y(0) = [0.0], y' = 0 with abs_tol = 0.0, rel_tol = 1e-6 -> .converged
	y0 := [0.0]
	mut y_out := [1.0]
	defer {
		unsafe {
			y0.free()
			y_out.free()
		}
	}
	mut oprob := new_ode_problem(0.0, 1.0, .seconds, y0, helper_rhs_zero, unsafe { nil }) or {
		panic(err)
	}
	defer {
		oprob.destroy()
	}
	ig := new_integrator(strict_rk45_config(0.1, 1e-6, 0.5, 100, Tolerance{
		abs_tol: 0.0
		rel_tol: 1e-6
	}) or { panic(err) }) or { panic(err) }
	mut osol := ig.solve(&bg, &oprob) or { panic(err) }
	defer {
		osol.destroy()
	}
	assert osol.report().status == .converged
	osol.copy_final_state_into(mut y_out) or { panic(err) }
	assert y_out[0] == 0.0

	// Poisson 1D with N = 1, x0 = 0.0, x1 = 2e155, u_left = 1.0, u_right = 1.0, f = 0 -> u[1] == 1.0
	p_huge := Poisson1dProblem{
		x0:             0.0
		x1:             2e155
		u_left:         1.0
		u_right:        1.0
		interior_nodes: 1
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	gm_cfg := strict_gmres_config(10, 1, Tolerance{
		abs_tol: 0.0
		rel_tol: 1e-12
	}) or { panic(err) }
	mut psol := solve_poisson_1d(&bg, p_huge, gm_cfg) or { panic(err) }
	defer {
		psol.destroy()
	}
	assert psol.report().status == .converged
	mut xs := [0.0, 0.0, 0.0]
	mut us := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			xs.free()
			us.free()
		}
	}
	psol.copy_values_into(mut xs, mut us) or { panic(err) }
	assert math.abs(us[1] - 1.0) < 1e-12

	// Extreme x1 = 1e200 -> inv_h2 == 0.0 -> err_overflow (231012)
	p_ovf := Poisson1dProblem{
		x0:             0.0
		x1:             1e200
		u_left:         1.0
		u_right:        1.0
		interior_nodes: 1
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_ovf := [0.0]
	defer {
		unsafe { rhs_ovf.free() }
	}
	if mut _ := assemble_poisson_1d_into(p_ovf, mut rhs_ovf) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Constrained callback returning finite objective 0.0 and NaN constraint -> .non_finite
	lo := [-5.0]
	hi := [5.0]
	rels := [ConstraintRelation.eq]
	x0 := [0.0]
	mut lam := [0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels.free()
			x0.free()
			lam.free()
		}
	}
	mut cprob := new_constrained_problem(lo, hi, rels, helper_constrained_nan_cons, unsafe { nil }) or {
		panic(err)
	}
	defer {
		cprob.destroy()
	}
	ccfg := strict_constrained_config(5, Tolerance{
		abs_tol: 1e-8
		rel_tol: 1e-8
	}) or { panic(err) }
	mut csol := solve_constrained(&bg, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol.destroy()
	}
	assert csol.report().status == .non_finite
	assert !csol.report().has_solution()
	if _ := csol.copy_multipliers_into(mut lam) {
		assert false
	} else {
		assert errors.code_of(err) == err_no_solution
		errors.destroy_error(err)
	}
}

fn helper_rhs_poly5(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = y
	_ = user_data
	t2 := t * t
	dydt[0] = 6.0 * t2 * t2 * t
}

fn helper_rhs_record_nonfinite(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	flag := unsafe { &bool(user_data) }
	if !math.is_finite(y[0]) {
		unsafe {
			*flag = true
		}
	}
	dydt[0] = 1e308
}

fn helper_rhs_const_one_check_finite(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	flag := unsafe { &bool(user_data) }
	if !math.is_finite(y[0]) {
		unsafe {
			*flag = true
		}
	}
	dydt[0] = 1.0
}

fn helper_constrained_scaled_le(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	dx := x[0] - 1.0
	grad_f[0] = 2.0 * dx
	c_vals[0] = 1e-151 * (1.0 - x[0])
	c_jac[0] = -1e-151
	return dx * dx
}

fn test_hardening_rk45_ratio_sq_overflow_rejects_step() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// RK45: smooth polynomial y'(t) = 6*t^5 with abs_tol = 1e-200, rel_tol = 0.0.
	// First step produces finite ratio ~ 1e191 whose square overflows f64;
	// solver must reject/shrink step to .step_underflow, NEVER falsely report .non_finite.
	y0_p := [0.0]
	defer {
		unsafe { y0_p.free() }
	}
	mut oprob_p := new_ode_problem(0.0, 0.1, .seconds, y0_p, helper_rhs_poly5, unsafe { nil }) or {
		panic(err)
	}
	defer {
		oprob_p.destroy()
	}
	ig_p := new_integrator(strict_rk45_config(0.1, 1e-3, 0.1, 50, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	mut osol_p := ig_p.solve(&bg, &oprob_p) or { panic(err) }
	defer {
		osol_p.destroy()
	}
	assert osol_p.report().status == .step_underflow
	assert osol_p.report().rejected_steps > 0
}

fn test_hardening_ode_nonfinite_stage_never_reaches_rhs() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// RK4 & RK45 under .reject must never pass non-finite intermediate stage y_tmp into user rhs.
	y0_big := [1e308]
	defer {
		unsafe { y0_big.free() }
	}
	mut saw_nonfinite_rk4 := false
	mut oprob_rk4 := new_ode_problem(0.0, 2.0, .seconds, y0_big, helper_rhs_record_nonfinite,
		unsafe { voidptr(&saw_nonfinite_rk4) }) or { panic(err) }
	defer {
		oprob_rk4.destroy()
	}
	ig_rk4 := new_integrator(strict_rk4_config(2.0, 4) or { panic(err) }) or { panic(err) }
	mut sol_rk4 := ig_rk4.solve(&bg, &oprob_rk4) or { panic(err) }
	defer {
		sol_rk4.destroy()
	}
	assert sol_rk4.report().status == .non_finite
	assert !saw_nonfinite_rk4

	mut saw_nonfinite_rk45 := false
	mut oprob_rk45 := new_ode_problem(0.0, 10.0, .seconds, y0_big, helper_rhs_record_nonfinite,
		unsafe { voidptr(&saw_nonfinite_rk45) }) or { panic(err) }
	defer {
		oprob_rk45.destroy()
	}
	ig_rk45 := new_integrator(strict_rk45_config(10.0, 1e-3, 10.0, 10, Tolerance{
		abs_tol: 1e-6
		rel_tol: 1e-6
	}) or { panic(err) }) or { panic(err) }
	mut sol_rk45 := ig_rk45.solve(&bg, &oprob_rk45) or { panic(err) }
	defer {
		sol_rk45.destroy()
	}
	assert sol_rk45.report().status == .non_finite
	assert !saw_nonfinite_rk45

	// Implicit Euler under .reject must never pass overflowed y_pert (+Inf) to user rhs.
	mut saw_nonfinite_ie := false
	mut oprob_ie := new_ode_problem(0.0, 1.0, .seconds, y0_big, helper_rhs_const_one_check_finite,
		unsafe { voidptr(&saw_nonfinite_ie) }) or { panic(err) }
	defer {
		oprob_ie.destroy()
	}
	ie_cfg := IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 8
		newton_fd_step:   10.0
		nan_policy:       .reject
	}
	ig_ie := new_integrator(ie_cfg) or { panic(err) }
	mut sol_ie := ig_ie.solve(&bg, &oprob_ie) or { panic(err) }
	defer {
		sol_ie.destroy()
	}
	assert sol_ie.report().status == .non_finite
	assert !saw_nonfinite_ie
}

fn test_hardening_poisson_diag_overflow_reports_err_overflow() {
	// Poisson 1D where inv_h2 = 1e308 is finite, but diag = 2 * inv_h2 overflows -> err_overflow (231012).
	p_diag_ovf := Poisson1dProblem{
		x0:             0.0
		x1:             2e-154
		u_left:         0.0
		u_right:        0.0
		interior_nodes: 1
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_buf := [0.0]
	defer {
		unsafe { rhs_buf.free() }
	}
	if mut csr := assemble_poisson_1d_into(p_diag_ovf, mut rhs_buf) {
		csr.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn test_hardening_cg_rz_underflow_reports_breakdown() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// CG on 2x2 SPD matrix diag(2.0, 1.0) where rz_new underflows to 0.0 mid-solve while
	// residual is above abs_tol: must return .breakdown, NEVER .not_spd or .non_finite.
	rp2 := [0, 1, 2]
	ci2 := [0, 1]
	va2 := [2.0, 1.0]
	b_under := [1e-170, 1e-150]
	mut x_under := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b_under.free()
			x_under.free()
		}
	}
	mut a_spd := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a_spd.destroy()
	}
	rep_cg := solve_linear_into(&bg, &a_spd, b_under, mut x_under, strict_cg_config(10,
		Tolerance{
			abs_tol: 1e-200
			rel_tol: 0.0
		}) or { panic(err) }) or { panic(err) }
	assert rep_cg.status == .breakdown
}

fn test_hardening_gmres_bicgstab_propagate_inf_reports_non_finite() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// GMRES and BiCGSTAB under .propagate with +Inf rhs: must report .non_finite (not .breakdown).
	rp1 := [0, 1]
	ci1 := [0]
	va1 := [2.0]
	b_inf := [math.inf(1)]
	mut x_inf := [0.0]
	defer {
		unsafe {
			rp1.free()
			ci1.free()
			va1.free()
			b_inf.free()
			x_inf.free()
		}
	}
	mut a1 := sparse.new_csr(1, 1, rp1, ci1, va1, .reject) or { panic(err) }
	defer {
		a1.destroy()
	}
	gm_prop := LinearSolveConfig{
		method:             .gmres
		max_iters:          5
		restart_dim:        1
		tol:                Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		fp_mode:            .strict
		nan_policy:         .propagate
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	rep_gm := solve_linear_into(&bg, &a1, b_inf, mut x_inf, gm_prop) or { panic(err) }
	assert rep_gm.status == .non_finite

	bi_prop := LinearSolveConfig{
		method:             .bicgstab
		max_iters:          5
		restart_dim:        0
		tol:                Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		fp_mode:            .strict
		nan_policy:         .propagate
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	rep_bi := solve_linear_into(&bg, &a1, b_inf, mut x_inf, bi_prop) or { panic(err) }
	assert rep_bi.status == .non_finite
}

fn test_hardening_constrained_le_penalty_overflow() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Constrained inequality with large penalty where t^2 overflows but li*ci + 0.5*rho*ci^2 is finite.
	lo := [0.0]
	hi := [2.0]
	rels := [ConstraintRelation.le]
	x0 := [0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels.free()
			x0.free()
		}
	}
	mut cprob := new_constrained_problem(lo, hi, rels, helper_constrained_scaled_le, unsafe { nil }) or {
		panic(err)
	}
	defer {
		cprob.destroy()
	}
	ccfg := ConstrainedConfig{
		max_outer_iters: 10
		initial_penalty: 1e306
		penalty_scale:   1.5
		max_penalty:     1e307
		constraint_tol:  Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		inner_method:    .gradient_descent
		inner_max_iters: 400
		inner_max_evals: 2000
		inner_grad_tol:  1e-8
		nan_policy:      .reject
	}
	mut csol := solve_constrained(&bg, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol.destroy()
	}
	assert csol.report().status == .converged
	mut x_sol := [0.0]
	defer {
		unsafe { x_sol.free() }
	}
	csol.copy_primal_into(mut x_sol) or { panic(err) }
	assert math.abs(x_sol[0] - 1.0) < 1e-6
}

fn test_hardening_constrained_kkt_proj_grad_norm_propagates_nan() {
	// White-box: kkt_proj_grad_norm must never swallow NaN into 0.0.
	k_lo := [0.0, 0.0, 1.0]
	k_hi := [2.0, 2.0, 1.0]
	k_x := [0.0, 1.0, 1.0]
	k_g1 := [0.0, math.nan(), 0.0]
	k_g2 := [math.nan(), 0.0, 0.0]
	k_g3 := [0.0, 0.0, math.nan()]
	defer {
		unsafe {
			k_lo.free()
			k_hi.free()
			k_x.free()
			k_g1.free()
			k_g2.free()
			k_g3.free()
		}
	}
	assert !math.is_finite(kkt_proj_grad_norm(3, k_x, k_lo, k_hi, k_g1))
	assert !math.is_finite(kkt_proj_grad_norm(3, k_x, k_lo, k_hi, k_g2))
	assert !math.is_finite(kkt_proj_grad_norm(3, k_x, k_lo, k_hi, k_g3))
}

fn helper_rhs_no_real_root(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = 1.0 + 1e18 * y[0] * y[0]
}

fn helper_rhs_neg_huge(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = -1e308
}

struct NewtonCancelState {
mut:
	calls  int
	handle &bctx.Cancel = unsafe { nil }
}

fn helper_rhs_cancel_second_call(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	mut st := unsafe { &NewtonCancelState(user_data) }
	st.calls++
	if st.calls == 2 {
		st.handle.cancel()
	}
	dydt[0] = -10.0 * y[0] - 1.0
}

fn helper_rhs_subnormal_pulse(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = y
	_ = user_data
	dydt[0] = if t == 0.0 { 1e20 } else { 0.0 }
}

fn helper_rhs_const_1e300(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = 1e300
}

fn helper_constrained_cs_witness(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	grad_f[0] = -0.5 * x[0] - 1.5
	c_vals[0] = x[0]
	c_jac[0] = 1.0
	return -0.25 * x[0] * x[0] - 1.5 * x[0]
}

fn helper_poisson_const_one_rhs(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return 1.0
}

fn test_hardening_implicit_euler_residual_fd_collapse_and_cancel() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// B2: Backward Euler equation y - 0 - 1*(1 + 1e18*y^2) = 0 has NO real root.
	// Small Newton delta (-1e-11) must NOT trigger false convergence when |g| ~= 1.
	y0_z := [0.0]
	defer {
		unsafe { y0_z.free() }
	}
	mut p_noroot := new_ode_problem(0.0, 1.0, .seconds, y0_z, helper_rhs_no_real_root,
		unsafe { nil }) or { panic(err) }
	defer {
		p_noroot.destroy()
	}
	ig_noroot := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 8
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_noroot := ig_noroot.solve(&bg, &p_noroot) or { panic(err) }
	defer {
		s_noroot.destroy()
	}
	assert s_noroot.report().status == .breakdown

	// M5: newton_fd_step = 1e-20 at y = 1.0 collapses y_pert == y_next -> .breakdown (never fake J=I).
	y0_one := [1.0]
	defer {
		unsafe { y0_one.free() }
	}
	mut p_fd := new_ode_problem(0.0, 1.0, .seconds, y0_one, helper_rhs_stiff_decay, unsafe { nil }) or {
		panic(err)
	}
	defer {
		p_fd.destroy()
	}
	ig_fd := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		newton_max_iters: 4
		newton_fd_step:   1e-20
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_fd := ig_fd.solve(&bg, &p_fd) or { panic(err) }
	defer {
		s_fd.destroy()
	}
	assert s_fd.report().status == .breakdown

	// Rev M1: h * f overflows gi in Implicit Euler under .reject -> .non_finite.
	y0_big := [1e308]
	defer {
		unsafe { y0_big.free() }
	}
	mut p_gi := new_ode_problem(0.0, 2.0, .seconds, y0_big, helper_rhs_neg_huge, unsafe { nil }) or {
		panic(err)
	}
	defer {
		p_gi.destroy()
	}
	ig_gi := new_integrator(strict_implicit_euler_config(2.0, 4, Tolerance{
		abs_tol: 1e-8
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	mut s_gi := ig_gi.solve(&bg, &p_gi) or { panic(err) }
	defer {
		s_gi.destroy()
	}
	assert s_gi.report().status == .non_finite

	// Rev M1 / Adv M5: cancellation during Newton iteration stops promptly with .canceled.
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2) or { panic(err) }
	defer {
		ch.close()
		cctx.destroy()
	}
	mut nc := NewtonCancelState{
		calls:  0
		handle: &ch
	}
	mut p_can := new_ode_problem(0.0, 1.0, .seconds, y0_one, helper_rhs_cancel_second_call,
		unsafe { voidptr(&nc) }) or { panic(err) }
	defer {
		p_can.destroy()
	}
	ig_can := new_integrator(strict_implicit_euler_config(1.0, 4, Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}) or { panic(err) }) or { panic(err) }
	mut s_can := ig_can.solve(&cctx, &p_can) or { panic(err) }
	defer {
		s_can.destroy()
	}
	assert s_can.report().status == .canceled
	assert s_can.report().accepted_steps == 0
	assert nc.calls == 2
}

fn test_hardening_gmres_approx_true_residual_subnormal_and_cg_underflow() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// B3: GMRES in .approx mode must verify true residual before committing convergence.
	rp3 := [0, 3, 4, 5]
	ci3 := [0, 1, 2, 1, 2]
	va3 := [1e16, 1.0, -1e16, 1.0, 1.0]
	b3 := [0.0, 1.0, 1.0]
	mut x3 := [1.0, 1.0, 1.0]
	defer {
		unsafe {
			rp3.free()
			ci3.free()
			va3.free()
			b3.free()
			x3.free()
		}
	}
	mut a3 := sparse.new_csr(3, 3, rp3, ci3, va3, .reject) or { panic(err) }
	defer {
		a3.destroy()
	}
	gm_approx := LinearSolveConfig{
		method:             .gmres
		max_iters:          10
		restart_dim:        3
		tol:                Tolerance{
			abs_tol: 1e-12
			rel_tol: 0.0
		}
		fp_mode:            .approx
		nan_policy:         .reject
		alias_policy:       .forbid_overlap
		initial_guess_mode: .from_dst
	}
	rep_gm3 := solve_linear_into(&bg, &a3, b3, mut x3, gm_approx) or { panic(err) }
	if rep_gm3.status == .converged {
		true_r := a3.residual_l2(x3, b3, .reject) or { panic(err) }
		assert true_r <= 1e-12
	}

	// M2 (GMRES): subnormal Arnoldi subdiagonal h_next = 1e-310 must normalize via division, not break down.
	rp2 := [0, 1, 3]
	ci2 := [0, 0, 1]
	va2 := [1.0, 1e-310, 1.0]
	b2 := [1.0, 0.0]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	rep_sub := solve_linear_into(&bg, &a2, b2, mut x2, strict_gmres_config(10, 2, Tolerance{
		abs_tol: 1e-320
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	assert rep_sub.status == .converged
	assert x2[0] == 1.0 && x2[1] == -1e-310

	// M2 (BiCGSTAB): .propagate with overflowing SpMV must report .non_finite, not .breakdown.
	rp1 := [0, 1]
	ci1 := [0]
	va_huge := [1e308]
	b_two := [2.0]
	mut x_two := [0.0]
	defer {
		unsafe {
			rp1.free()
			ci1.free()
			va_huge.free()
			b_two.free()
			x_two.free()
		}
	}
	mut a_huge := sparse.new_csr(1, 1, rp1, ci1, va_huge, .reject) or { panic(err) }
	defer {
		a_huge.destroy()
	}
	bi_prop := LinearSolveConfig{
		method:             .bicgstab
		max_iters:          5
		restart_dim:        0
		tol:                Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		fp_mode:            .strict
		nan_policy:         .propagate
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	rep_bi_ovf := solve_linear_into(&bg, &a_huge, b_two, mut x_two, bi_prop) or { panic(err) }
	assert rep_bi_ovf.status == .non_finite

	// M1 (CG): SPD A = [1e-30], b = [1e-150] underflows p_ap to 0.0 -> .breakdown, NOT .not_spd.
	va_small := [1e-30]
	b_small := [1e-150]
	mut x_small := [0.0]
	defer {
		unsafe {
			va_small.free()
			b_small.free()
			x_small.free()
		}
	}
	mut a_small := sparse.new_csr(1, 1, rp1, ci1, va_small, .reject) or { panic(err) }
	defer {
		a_small.destroy()
	}
	rep_cg_u := solve_linear_into(&bg, &a_small, b_small, mut x_small, strict_cg_config(10,
		Tolerance{
			abs_tol: 1e-200
			rel_tol: 0.0
		}) or { panic(err) }) or { panic(err) }
	assert rep_cg_u.status == .breakdown
}

fn test_hardening_rk45_subnormal_reject_and_rk4_subnormal_increment() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	delta := math.f64_from_bits(u64(1))
	y0 := [0.0]
	mut y_out := [0.0]
	defer {
		unsafe {
			y0.free()
			y_out.free()
		}
	}

	// M3: RK45 rejection at h = 2*min_subnormal must make progress to min_step and report .step_underflow.
	mut p_sub := new_ode_problem(0.0, 4.0 * delta, .seconds, y0, helper_rhs_subnormal_pulse,
		unsafe { nil }) or { panic(err) }
	defer {
		p_sub.destroy()
	}
	ig_sub := new_integrator(strict_rk45_config(2.0 * delta, delta, 4.0 * delta, 20, Tolerance{
		abs_tol: 0.0
		rel_tol: 1e-30
	}) or { panic(err) }) or { panic(err) }
	mut s_sub := ig_sub.solve(&bg, &p_sub) or { panic(err) }
	defer {
		s_sub.destroy()
	}
	assert s_sub.report().status == .step_underflow

	// M4: RK4 at h = min_subnormal with constant rhs = 1e300 must not underflow h/6 to 0.
	mut p_rk4 := new_ode_problem(0.0, delta, .seconds, y0, helper_rhs_const_1e300, unsafe { nil }) or {
		panic(err)
	}
	defer {
		p_rk4.destroy()
	}
	ig_rk4 := new_integrator(strict_rk4_config(delta, 4) or { panic(err) }) or { panic(err) }
	mut s_rk4 := ig_rk4.solve(&bg, &p_rk4) or { panic(err) }
	defer {
		s_rk4.destroy()
	}
	assert s_rk4.report().status == .converged
	s_rk4.copy_final_state_into(mut y_out) or { panic(err) }
	assert y_out[0] > 4e-24 && y_out[0] < 6e-24
}

fn test_hardening_constrained_penalty_and_complementary_slackness_and_poisson() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// H1: scale-aware penalty witnesses (overflow cancellation & subnormal rho underflow).
	term_ovf := aug_lag_active_term(1e154, 0.4, -2e154)
	assert math.is_finite(term_ovf) && math.abs(term_ovf - (-1.2e308)) < 1e294
	term_sub := aug_lag_active_term(0.0, math.f64_from_bits(u64(1)), 1e300)
	assert math.is_finite(term_sub) && term_sub > 2e276

	// H2: complementary slackness prevents false convergence at x = -1 with lambda*c = -2.
	lo := [-1.0]
	hi := [3.0]
	rels := [ConstraintRelation.le]
	x0 := [3.0]
	mut x_sol := [0.0]
	mut lam := [0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels.free()
			x0.free()
			x_sol.free()
			lam.free()
		}
	}
	mut cprob := new_constrained_problem(lo, hi, rels, helper_constrained_cs_witness,
		unsafe { nil }) or { panic(err) }
	defer {
		cprob.destroy()
	}
	ccfg := ConstrainedConfig{
		max_outer_iters: 20
		initial_penalty: 1.0
		penalty_scale:   2.0
		max_penalty:     1.0
		constraint_tol:  Tolerance{
			abs_tol: 1e-6
			rel_tol: 1e-6
		}
		inner_method:    .gradient_descent
		inner_max_iters: 400
		inner_max_evals: 2000
		inner_grad_tol:  1e-8
		nan_policy:      .reject
	}
	mut csol := solve_constrained(&bg, &cprob, x0, ccfg) or { panic(err) }
	defer {
		csol.destroy()
	}
	if csol.report().status == .converged {
		csol.copy_primal_into(mut x_sol) or { panic(err) }
		csol.copy_multipliers_into(mut lam) or { panic(err) }
		assert math.abs(lam[0] * x_sol[0]) <= 1e-5
		assert math.abs(x_sol[0]) < 1e-4
	}

	// H5: Poisson 1D compensated boundary accumulation does not erase forcing term.
	p_comp := Poisson1dProblem{
		x0:             0.0
		x1:             2.0
		u_left:         1e16
		u_right:        -1e16
		interior_nodes: 1
		rhs:            helper_poisson_const_one_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_c := [0.0]
	defer {
		unsafe { rhs_c.free() }
	}
	mut a_c := assemble_poisson_1d_into(p_comp, mut rhs_c) or { panic(err) }
	defer {
		a_c.destroy()
	}
	assert rhs_c[0] == 1.0
	mut psol_c := solve_poisson_1d(&bg, p_comp, strict_cg_config(10, Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	}) or { panic(err) }) or { panic(err) }
	defer {
		psol_c.destroy()
	}
	assert psol_c.report().status == .converged
	mut xs_c := [0.0, 0.0, 0.0]
	mut us_c := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			xs_c.free()
			us_c.free()
		}
	}
	psol_c.copy_values_into(mut xs_c, mut us_c) or { panic(err) }
	assert math.abs(us_c[1] - 0.5) < 1e-12

	// H3: Poisson 1D validates array byte capacity before allocation.
	p_byte_ovf := Poisson1dProblem{
		x0:             0.0
		x1:             1.0
		u_left:         0.0
		u_right:        0.0
		interior_nodes: int(u64(1) << 60)
		rhs:            helper_poisson_zero_rhs
		user_data:      unsafe { nil }
	}
	if _ := p_byte_ovf.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn helper_rhs_stiff_cos_1e12(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	dydt[0] = -1e12 * (y[0] - math.cos(t))
}

fn helper_rhs_const_min_sub(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.f64_from_bits(u64(1))
}

fn helper_rhs_cancel_third_call_no_root(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	mut st := unsafe { &NewtonCancelState(user_data) }
	st.calls++
	if st.calls == 3 {
		st.handle.cancel()
	}
	dydt[0] = 1.0 + 1e18 * y[0] * y[0]
}

fn helper_constrained_fma_mult_eval(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	grad_f[0] = 0.0
	c_vals[0] = -2.0
	c_jac[0] = 1.0
	return 0.0
}

fn helper_poisson_huge_rhs(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return 1e308
}

fn test_hardening_r3_stiff_implicit_euler_rk4_tiny_k_cg_spmv_and_fma() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Rev H1: stiff Implicit Euler y' = -1e12 * (y - cos(t)) must converge across all 100 steps.
	y0_stiff := [1.0]
	mut y_stiff_out := [0.0]
	defer {
		unsafe {
			y0_stiff.free()
			y_stiff_out.free()
		}
	}
	mut p_stiff := new_ode_problem(0.0, 1.0, .seconds, y0_stiff, helper_rhs_stiff_cos_1e12,
		unsafe { nil }) or { panic(err) }
	defer {
		p_stiff.destroy()
	}
	ig_stiff := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        200
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_stiff := ig_stiff.solve(&bg, &p_stiff) or { panic(err) }
	defer {
		s_stiff.destroy()
	}
	assert s_stiff.report().status == .converged
	assert s_stiff.report().accepted_steps == 100
	s_stiff.copy_final_state_into(mut y_stiff_out) or { panic(err) }
	assert math.abs(y_stiff_out[0] - math.cos(1.0)) < 1e-6

	// Adv L1: cancellation during updated-residual eval on final Newton iter reports .canceled (not .breakdown).
	y0_z := [0.0]
	defer {
		unsafe { y0_z.free() }
	}
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2) or { panic(err) }
	defer {
		ch.close()
		cctx.destroy()
	}
	mut nc := NewtonCancelState{
		calls:  0
		handle: &ch
	}
	mut p_can_fin := new_ode_problem(0.0, 1.0, .seconds, y0_z, helper_rhs_cancel_third_call_no_root,
		unsafe { voidptr(&nc) }) or { panic(err) }
	defer {
		p_can_fin.destroy()
	}
	ig_can_fin := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 1
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_can_fin := ig_can_fin.solve(&cctx, &p_can_fin) or { panic(err) }
	defer {
		s_can_fin.destroy()
	}
	assert s_can_fin.report().status == .canceled

	// Adv H1: RK4 with huge h = 2^1000 and min_subnormal derivative k = 2^-1074 gives 2^-74 (not 0.0).
	h_huge := math.ldexp(1.0, 1000)
	mut y_rk4_out := [0.0]
	defer {
		unsafe { y_rk4_out.free() }
	}
	mut p_tiny_k := new_ode_problem(0.0, h_huge, .seconds, y0_z, helper_rhs_const_min_sub,
		unsafe { nil }) or { panic(err) }
	defer {
		p_tiny_k.destroy()
	}
	ig_tiny_k := new_integrator(strict_rk4_config(h_huge, 4) or { panic(err) }) or { panic(err) }
	mut s_tiny_k := ig_tiny_k.solve(&bg, &p_tiny_k) or { panic(err) }
	defer {
		s_tiny_k.destroy()
	}
	assert s_tiny_k.report().status == .converged
	s_tiny_k.copy_final_state_into(mut y_rk4_out) or { panic(err) }
	expected_y := math.ldexp(1.0, -74)
	assert math.abs(y_rk4_out[0] - expected_y) <= expected_y * 1e-12

	// Adv H4: quadratic f64 workspace byte-capacity preflight rejects 2^30 * 2^30 -> err_overflow.
	if _ := checked_f64_workspace_len(int(u64(1) << 30), int(u64(1) << 30)) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Adv M2: CG with SPD A = [1e-200], b = [1e-150] where Ap = 1e-350 underflows to 0 -> .breakdown (NOT .not_spd).
	rp1 := [0, 1]
	ci1 := [0]
	va_tiny := [1e-200]
	b_tiny := [1e-150]
	mut x_tiny := [0.0]
	defer {
		unsafe {
			rp1.free()
			ci1.free()
			va_tiny.free()
			b_tiny.free()
			x_tiny.free()
		}
	}
	mut a_tiny := sparse.new_csr(1, 1, rp1, ci1, va_tiny, .reject) or { panic(err) }
	defer {
		a_tiny.destroy()
	}
	rep_cg_ap0 := solve_linear_into(&bg, &a_tiny, b_tiny, mut x_tiny, strict_cg_config(10,
		Tolerance{
			abs_tol: 1e-200
			rel_tol: 0.0
		}) or { panic(err) }) or { panic(err) }
	assert rep_cg_ap0.status == .breakdown

	// Adv M3: aug_lag_eval_fn uses FMA for li + rho*ci so li=1.5e308, rho=1e308, ci=-2 stays finite (-5e307).
	mut rels_eq := [ConstraintRelation.eq]
	mut lam_fma := [1.5e308]
	mut gf_fma := [0.0]
	mut cv_fma := [0.0]
	mut cj_fma := [0.0]
	mut grad_out := [0.0]
	x_fma := [0.0]
	defer {
		unsafe {
			rels_eq.free()
			lam_fma.free()
			gf_fma.free()
			cv_fma.free()
			cj_fma.free()
			grad_out.free()
			x_fma.free()
		}
	}
	mut st_fma := AugLagState{
		n_vars:     1
		n_cons:     1
		eval_fn:    helper_constrained_fma_mult_eval
		user_data:  unsafe { nil }
		rels:       rels_eq
		nan_policy: .reject
		lambda:     lam_fma
		rho:        1e308
		grad_f:     gf_fma
		c_vals:     cv_fma
		c_jac:      cj_fma
		evals:      0
	}
	aug_val := aug_lag_eval_fn(x_fma, mut grad_out, unsafe { voidptr(&st_fma) }) or { panic(err) }
	assert math.is_finite(aug_val) && math.abs(aug_val - (-1e308)) < 1e294
	assert math.is_finite(grad_out[0]) && math.abs(grad_out[0] - (-5e307)) < 1e294

	// Adv M4: Poisson compensated 3-term sum handles finite cancellation at 1e308 without premature overflow.
	s3 := sum3_compensated(1e308, 1e308, -1e308) or { panic(err) }
	assert s3 == 1e308
	p_huge_rhs := Poisson1dProblem{
		x0:             0.0
		x1:             2.0
		u_left:         1e308
		u_right:        -1e308
		interior_nodes: 1
		rhs:            helper_poisson_huge_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_h := [0.0]
	defer {
		unsafe { rhs_h.free() }
	}
	mut a_h := assemble_poisson_1d_into(p_huge_rhs, mut rhs_h) or { panic(err) }
	defer {
		a_h.destroy()
	}
	assert rhs_h[0] == 1e308
}

fn helper_rhs_adv_b2_no_root(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	z := 1e15 * y[0]
	zp1 := 1.0 + z
	g := 1.0 + z + (z * z) / 8.0 + 4.0 * z * z * zp1 * zp1
	dydt[0] = y[0] - g
}

fn helper_rhs_const_2_1000(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.ldexp(1.0, 1000)
}

fn helper_poisson_two_subnormal_rhs(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return math.f64_from_bits(u64(2))
}

fn test_hardening_r4_adv_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R3 B2: Implicit Euler must reject g(y) = 1 + z + z^2/8 + 4*z^2*(1+z)^2 (no real root, g >= 1/16).
	y0_z := [0.0]
	defer {
		unsafe { y0_z.free() }
	}
	mut p_b2 := new_ode_problem(0.0, 1.0, .seconds, y0_z, helper_rhs_adv_b2_no_root, unsafe { nil }) or {
		panic(err)
	}
	defer {
		p_b2.destroy()
	}
	ig_b2 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 8
		newton_fd_step:   1e-19
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b2 := ig_b2.solve(&bg, &p_b2) or { panic(err) }
	defer {
		s_b2.destroy()
	}
	assert s_b2.report().status == .breakdown

	// Adv R3 H1: RK4 with subnormal h = 4*delta and 5*delta and k = 2^1000 must stay exact (not 20%/50% error).
	delta := math.f64_from_bits(u64(1))
	mut y_sub_out := [0.0]
	defer {
		unsafe { y_sub_out.free() }
	}
	sub_mults := [4, 5, 7]!
	for mult in sub_mults {
		h_sub := f64(mult) * delta
		mut p_sub := new_ode_problem(0.0, h_sub, .seconds, y0_z, helper_rhs_const_2_1000,
			unsafe { nil }) or { panic(err) }
		ig_sub := new_integrator(strict_rk4_config(h_sub, 4) or { panic(err) }) or { panic(err) }
		mut s_sub := ig_sub.solve(&bg, &p_sub) or { panic(err) }
		assert s_sub.report().status == .converged
		s_sub.copy_final_state_into(mut y_sub_out) or { panic(err) }
		expected := f64(mult) * math.ldexp(1.0, -74)
		assert math.abs(y_sub_out[0] - expected) <= expected * 1e-12
		s_sub.destroy()
		p_sub.destroy()
	}

	// Adv R3 M1: 5D CG with A = min_subnormal * I_5, b = [1e-150; 5] must report .breakdown (NOT .not_spd).
	rp5 := [0, 1, 2, 3, 4, 5]
	ci5 := [0, 1, 2, 3, 4]
	va5 := [delta, delta, delta, delta, delta]
	b5 := [1e-150, 1e-150, 1e-150, 1e-150, 1e-150]
	mut x5 := [0.0, 0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp5.free()
			ci5.free()
			va5.free()
			b5.free()
			x5.free()
		}
	}
	mut a5 := sparse.new_csr(5, 5, rp5, ci5, va5, .reject) or { panic(err) }
	defer {
		a5.destroy()
	}
	rep_cg5 := solve_linear_into(&bg, &a5, b5, mut x5, strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	assert rep_cg5.status == .breakdown

	// Adv R3 M2: sum3_compensated and Poisson 1D preserve 2*delta alongside +1e308 / -1e308.
	two_delta := math.f64_from_bits(u64(2))
	s_sub := sum3_compensated(two_delta, 1e308, -1e308) or { panic(err) }
	assert math.f64_bits(s_sub) == math.f64_bits(two_delta)
	p_sub_rhs := Poisson1dProblem{
		x0:             0.0
		x1:             2.0
		u_left:         1e308
		u_right:        -1e308
		interior_nodes: 1
		rhs:            helper_poisson_two_subnormal_rhs
		user_data:      unsafe { nil }
	}
	mut rhs_s := [0.0]
	defer {
		unsafe { rhs_s.free() }
	}
	mut a_s := assemble_poisson_1d_into(p_sub_rhs, mut rhs_s) or { panic(err) }
	defer {
		a_s.destroy()
	}
	assert math.f64_bits(rhs_s[0]) == math.f64_bits(two_delta)

	// Adv R3 M3: aug_lag_active_term preserves FMA cancellation at li = -2^54, rho = 2^55*(1-2^-27), ci = 1+2^-27.
	li_c := -math.ldexp(1.0, 54)
	rho_c := math.ldexp(1.0 - math.ldexp(1.0, -27), 55)
	ci_c := 1.0 + math.ldexp(1.0, -27)
	act_c := aug_lag_active_term(li_c, rho_c, ci_c)
	assert math.abs(act_c - (-ci_c)) < 1e-12
}

fn helper_rhs_adv_r4_b1_coupled(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	x := y[0] - 1.0
	z := y[1] - 1.0
	g1 := 1.0 + math.ldexp(x, 56)
	g2 := g1 + 1.0 + math.ldexp(z * z, 76)
	dydt[0] = x - g1
	dydt[1] = z - g2
}

fn helper_rhs_adv_r4_b2_underflow(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	x := y[0] - 1.0
	dydt[0] = x - (math.ldexp(1.0, -1010) + math.ldexp(x * x, 26))
}

fn helper_rhs_adv_r4_h3_cancel(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	a := math.ldexp(1.0, 1023)
	if t == 0.0 {
		dydt[0] = -a
	} else if t == 0.5 {
		if y[0] < 0.0 {
			dydt[0] = a
		} else {
			dydt[0] = -0.5 * a
		}
	} else {
		dydt[0] = math.ldexp(1.0, -100)
	}
}

fn helper_rhs_adv_r4_l1_cancel4(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	mut st := unsafe { &NewtonCancelState(user_data) }
	st.calls++
	if st.calls == 4 {
		st.handle.cancel()
	}
	dydt[0] = -math.ldexp(y[0] - 1.0, 56) - 1.0
}

fn test_hardening_r5_adv_round4_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R4 B1: coupled 2D system with no common root (g2 - g1 >= 1 everywhere) -> .breakdown.
	y0_2d := [1.0, 1.0]
	defer {
		unsafe { y0_2d.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_2d, helper_rhs_adv_r4_b1_coupled,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Adv R4 B2: strictly positive scalar residual whose product gi_cur * gi_pr underflows to 0 -> .breakdown.
	y0_1 := [1.0]
	defer {
		unsafe { y0_1.free() }
	}
	mut p_b2 := new_ode_problem(0.0, 1.0, .seconds, y0_1, helper_rhs_adv_r4_b2_underflow,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b2.destroy()
	}
	ig_b2 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: math.ldexp(1.0, -1014)
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b2 := ig_b2.solve(&bg, &p_b2) or { panic(err) }
	defer {
		s_b2.destroy()
	}
	assert s_b2.report().status == .breakdown

	// Adv R4 L1: fourth-call cancellation during crossing probe -> .canceled, 0 accepted, 4 evals/calls.
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2) or { panic(err) }
	defer {
		ch.close()
		cctx.destroy()
	}
	mut nc4 := NewtonCancelState{
		calls:  0
		handle: &ch
	}
	mut p_l1 := new_ode_problem(0.0, 1.0, .seconds, y0_1, helper_rhs_adv_r4_l1_cancel4,
		unsafe { voidptr(&nc4) }) or { panic(err) }
	defer {
		p_l1.destroy()
	}
	ig_l1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_l1 := ig_l1.solve(&cctx, &p_l1) or { panic(err) }
	defer {
		s_l1.destroy()
	}
	assert s_l1.report().status == .canceled
	assert s_l1.report().accepted_steps == 0
	assert s_l1.report().evaluations == 4
	assert nc4.calls == 4

	// Adv R4 H3: RK4 fallback preserves small surviving k4 = 2^-100 when k1=-A, k2=A, k3=-A/2 (A=2^1023).
	y0_z := [0.0]
	mut y_h3 := [0.0]
	defer {
		unsafe {
			y0_z.free()
			y_h3.free()
		}
	}
	mut p_h3 := new_ode_problem(0.0, 1.0, .seconds, y0_z, helper_rhs_adv_r4_h3_cancel,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h3.destroy()
	}
	ig_h3 := new_integrator(strict_rk4_config(1.0, 4) or { panic(err) }) or { panic(err) }
	mut s_h3 := ig_h3.solve(&bg, &p_h3) or { panic(err) }
	defer {
		s_h3.destroy()
	}
	assert s_h3.report().status == .converged
	s_h3.copy_final_state_into(mut y_h3) or { panic(err) }
	exp_h3 := math.ldexp(1.0, -100) / 6.0
	assert math.abs(y_h3[0] - exp_h3) <= exp_h3 * 1e-12

	// Adv R4 M1: coupled subnormal SPD A = delta * [[1, -2], [-2, 5]], b = 2^-500 * [1, 3/8] -> .breakdown.
	delta := math.f64_from_bits(u64(1))
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [delta, -2.0 * delta, -2.0 * delta, 5.0 * delta]
	b2 := [math.ldexp(1.0, -500), math.ldexp(0.375, -500)]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	rep_cg2 := solve_linear_into(&bg, &a2, b2, mut x2, strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	assert rep_cg2.status == .breakdown

	// Adv R4 M2: aug_lag_active_term with subnormal-border rho = 2^-1022*(1-2^-27), ci = 2^1023*(1+2^-27), li = -1.
	rho_m2 := math.ldexp(1.0 - math.ldexp(1.0, -27), -1022)
	ci_m2 := math.ldexp(1.0 + math.ldexp(1.0, -27), 1023)
	act_m2 := aug_lag_active_term(-1.0, rho_m2, ci_m2)
	exp_m2 := -math.ldexp(ci_m2, -54)
	assert math.is_finite(act_m2) && math.abs(act_m2 - exp_m2) <= math.abs(exp_m2) * 1e-12
}

fn helper_rhs_adv_r5_b1_coupled_16th(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	x := y[0] - 1.0
	z := y[1] - 1.0
	g1 := 1.0 + math.ldexp(x, 56)
	g2 := g1 + 0.0625 + math.ldexp(z * z, 76)
	dydt[0] = x - g1
	dydt[1] = z - g2
}

fn helper_rhs_rev_r5_split_stiff(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	dydt[0] = -1e12 * y[0] + 1e12 * math.cos(t)
}

fn helper_rhs_rev_r5_coupled_2d_stiff(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	dydt[0] = -1e12 * (y[0] - y[1])
	dydt[1] = -y[1] + math.sin(t)
}

fn helper_rhs_adv_r5_rk4_cross_tier(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	h := math.ldexp(1.0, -1021)
	if t == 0.0 {
		dydt[0] = math.ldexp(1.0, 501) + math.ldexp(1.0, 449)
	} else if t < h {
		if y[0] > 0.0 {
			dydt[0] = -math.ldexp(1.0, 500)
		} else {
			dydt[0] = -math.ldexp(1.0, 448)
		}
	} else {
		dydt[0] = math.ldexp(1.0, 100)
	}
}

fn test_hardening_r6_round5_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R5 B1: coupled system with offset 1/16 (g2 - g1 >= 1/16) -> .breakdown.
	y0_2d := [1.0, 1.0]
	defer {
		unsafe { y0_2d.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_2d, helper_rhs_adv_r5_b1_coupled_16th,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Rev R5 H1 #1: split-form stiff y' = -1e12*y + 1e12*cos(t) -> .converged, 100 steps.
	y0_1 := [1.0]
	defer {
		unsafe { y0_1.free() }
	}
	mut p_sp := new_ode_problem(0.0, 1.0, .seconds, y0_1, helper_rhs_rev_r5_split_stiff,
		unsafe { nil }) or { panic(err) }
	defer {
		p_sp.destroy()
	}
	ig_stiff := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        200
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_sp := ig_stiff.solve(&bg, &p_sp) or { panic(err) }
	defer {
		s_sp.destroy()
	}
	assert s_sp.report().status == .converged && s_sp.report().accepted_steps == 100

	// Rev R5 H1 #2: coupled 2-D stiff y0' = -1e12*(y0-y1), y1' = -y1 + sin(t).
	// For coupled systems (n > 1), strict residual convergence is required: tol below the
	// float64 residual quantization floor (~h*lambda*eps = 2.2e-6) fails closed (.breakdown),
	// while tol above the quantization floor (1e-5) converges cleanly across all 100 steps.
	y0_c2 := [1.0, 0.5]
	defer {
		unsafe { y0_c2.free() }
	}
	mut p_c2 := new_ode_problem(0.0, 1.0, .seconds, y0_c2, helper_rhs_rev_r5_coupled_2d_stiff,
		unsafe { nil }) or { panic(err) }
	defer {
		p_c2.destroy()
	}
	mut s_c2_tight := ig_stiff.solve(&bg, &p_c2) or { panic(err) }
	defer {
		s_c2_tight.destroy()
	}
	assert s_c2_tight.report().status == .breakdown
	ig_stiff_c2 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        200
		tol:              Tolerance{
			abs_tol: 1e-5
			rel_tol: 1e-5
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_c2 := ig_stiff_c2.solve(&bg, &p_c2) or { panic(err) }
	defer {
		s_c2.destroy()
	}
	assert s_c2.report().status == .converged && s_c2.report().accepted_steps == 100

	// Adv R5 H3: RK4 cross-tier borrow preserves 2^-921 / 6 when hi cancels to 2^449 and lo cancels with -2^449.
	h_ct := math.ldexp(1.0, -1021)
	y0_z := [0.0]
	mut y_ct := [0.0]
	defer {
		unsafe {
			y0_z.free()
			y_ct.free()
		}
	}
	mut p_ct := new_ode_problem(0.0, h_ct, .seconds, y0_z, helper_rhs_adv_r5_rk4_cross_tier,
		unsafe { nil }) or { panic(err) }
	defer {
		p_ct.destroy()
	}
	ig_ct := new_integrator(strict_rk4_config(h_ct, 4) or { panic(err) }) or { panic(err) }
	mut s_ct := ig_ct.solve(&bg, &p_ct) or { panic(err) }
	defer {
		s_ct.destroy()
	}
	assert s_ct.report().status == .converged
	s_ct.copy_final_state_into(mut y_ct) or { panic(err) }
	exp_ct := math.ldexp(1.0, -921) / 6.0
	assert math.abs(y_ct[0] - exp_ct) <= exp_ct * 1e-12

	// Adv R5 M1: CG with partially-subnormal Ap (A = 2^-574*[[1,-2],[-2,5]], b = 2^-504*[5,1]) -> .breakdown.
	sc_a := math.ldexp(1.0, -574)
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [sc_a, -2.0 * sc_a, -2.0 * sc_a, 5.0 * sc_a]
	b2 := [math.ldexp(5.0, -504), math.ldexp(1.0, -504)]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	rep_cg_sub := solve_linear_into(&bg, &a2, b2, mut x2, strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	assert rep_cg_sub.status == .breakdown
}

fn helper_rhs_adv_r6_b1_det_flip(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	x := y[0] - 1.0
	z := y[1] - 1.0
	g1 := 1.0 + math.ldexp(x, 56) + math.ldexp(z, 60)
	g2 := g1 + 0.0625 + math.ldexp(z * z, 76)
	dydt[0] = x - g1
	dydt[1] = z - g2
}

fn helper_rhs_adv_r6_h3_split_boundary(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	h := math.ldexp(1.0, -1021)
	big_t := math.ldexp(1.0, 500)
	if t == 0.0 {
		dydt[0] = big_t
	} else if t < h {
		if y[0] > 0.0 {
			dydt[0] = -0.5 * (big_t - math.ldexp(1.0, 447))
		} else {
			dydt[0] = -math.ldexp(1.0, 444)
		}
	} else {
		dydt[0] = 0.0
	}
}

fn test_hardening_r7_adv_round6_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R6 B1: Banach perturbation norm ||J_fwd^-1 (J_bwd - J_fwd)||_inf = 24 >= 0.5 rejects det-flipping system.
	y0_2d := [1.0, 1.0]
	defer {
		unsafe { y0_2d.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_2d, helper_rhs_adv_r6_b1_det_flip,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Adv R6 H3: RK4 split-boundary folding preserves exact 2^-577 when hi = 2^500 cancels lo = -(2^500-2^447)-2^445.
	h_sb := math.ldexp(1.0, -1021)
	y0_z := [0.0]
	mut y_sb := [0.0]
	defer {
		unsafe {
			y0_z.free()
			y_sb.free()
		}
	}
	mut p_sb := new_ode_problem(0.0, h_sb, .seconds, y0_z, helper_rhs_adv_r6_h3_split_boundary,
		unsafe { nil }) or { panic(err) }
	defer {
		p_sb.destroy()
	}
	ig_sb := new_integrator(strict_rk4_config(h_sb, 4) or { panic(err) }) or { panic(err) }
	mut s_sb := ig_sb.solve(&bg, &p_sb) or { panic(err) }
	defer {
		s_sb.destroy()
	}
	assert s_sb.report().status == .converged
	s_sb.copy_final_state_into(mut y_sb) or { panic(err) }
	exp_sb := math.ldexp(1.0, -577)
	assert math.abs(y_sb[0] - exp_sb) <= exp_sb * 1e-12

	// Adv R6 M1: CG shift-0 negative subnormal Ap ([0, -delta]) escalates to shift 500 -> .breakdown (NOT .not_spd).
	delta := math.f64_from_bits(u64(1))
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [5.0 * delta, -7.0 * delta, -7.0 * delta, 10.0 * delta]
	b2 := [math.ldexp(1.0, -500), math.ldexp(83.0 / 128.0, -500)]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	rep_cg_m1 := solve_linear_into(&bg, &a2, b2, mut x2, strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }) or { panic(err) }
	assert rep_cg_m1.status == .breakdown
}

fn helper_rhs_adv_r7_b1_cross_term(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	x := y[0] - 1.0
	z := y[1] - 1.0
	g1 := 1.0 + math.ldexp(x, 56)
	g2 := g1 + 0.0625 + math.ldexp(z * g1, 60)
	dydt[0] = x - g1
	dydt[1] = z - g2
}

fn helper_rhs_adv_r7_h4_const_max(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.f64_from_bits(u64(0x7feee25284b47a91))
}

fn helper_rhs_adv_r7_h4_perturbed_max(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	h := 1.0361328125
	k := math.f64_from_bits(u64(0x7feee25284b47a91))
	if t == 0.0 {
		dydt[0] = math.f64_from_bits(u64(0x7feee25284b47a92))
	} else if t < h {
		_ = y
		dydt[0] = k
	} else {
		dydt[0] = math.f64_from_bits(u64(0x7feee25284b47a90))
	}
}

fn helper_rhs_rev_r7_m2_3d_stiff(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	dydt[0] = -3e12 * (y[0] - y[1])
	dydt[1] = -1e3 * (y[1] - y[2])
	dydt[2] = -y[2] + math.cos(t)
}

fn test_hardening_r8_round7_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R7 B1: coupled system with identical J_fwd == J_bwd and hidden z*g1 cross-term
	// (no common root: g1 = 0 => g2 = 1/16) must fail closed with .breakdown.
	y0_2d := [1.0, 1.0]
	defer {
		unsafe { y0_2d.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_2d, helper_rhs_adv_r7_b1_cross_term,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Rev R7 M2: 3-D coupled stiff chain at lambda = 3e12 (h*lambda = 3e10, residual floor ~6.7e-6).
	// Tight tol 1e-8 fails closed (.breakdown); tol 1e-4 above residual floor converges all 300+ steps.
	y0_3d := [1.0, 0.5, 0.25]
	defer {
		unsafe { y0_3d.free() }
	}
	mut p_3d := new_ode_problem(0.0, 3.0, .seconds, y0_3d, helper_rhs_rev_r7_m2_3d_stiff,
		unsafe { nil }) or { panic(err) }
	defer {
		p_3d.destroy()
	}
	ig_3d_tight := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        400
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_3d_t := ig_3d_tight.solve(&bg, &p_3d) or { panic(err) }
	defer {
		s_3d_t.destroy()
	}
	assert s_3d_t.report().status == .breakdown
	ig_3d_ok := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        400
		tol:              Tolerance{
			abs_tol: 1e-4
			rel_tol: 1e-4
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_3d_ok := ig_3d_ok.solve(&bg, &p_3d) or { panic(err) }
	defer {
		s_3d_ok.destroy()
	}
	assert s_3d_ok.report().status == .converged && s_3d_ok.report().accepted_steps >= 300

	// Adv R7 H4: RK4 constant and perturbed stages near max_f64 do not spuriously overflow.
	h_h4 := 1.0361328125
	y0_z := [0.0]
	mut y_h4 := [0.0]
	defer {
		unsafe {
			y0_z.free()
			y_h4.free()
		}
	}
	ig_h4 := new_integrator(strict_rk4_config(h_h4, 4) or { panic(err) }) or { panic(err) }
	mut p_h4c := new_ode_problem(0.0, h_h4, .seconds, y0_z, helper_rhs_adv_r7_h4_const_max,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h4c.destroy()
	}
	mut s_h4c := ig_h4.solve(&bg, &p_h4c) or { panic(err) }
	defer {
		s_h4c.destroy()
	}
	assert s_h4c.report().status == .converged
	s_h4c.copy_final_state_into(mut y_h4) or { panic(err) }
	assert y_h4[0] == math.max_f64

	mut p_h4p := new_ode_problem(0.0, h_h4, .seconds, y0_z, helper_rhs_adv_r7_h4_perturbed_max,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h4p.destroy()
	}
	mut s_h4p := ig_h4.solve(&bg, &p_h4p) or { panic(err) }
	defer {
		s_h4p.destroy()
	}
	assert s_h4p.report().status == .converged
	s_h4p.copy_final_state_into(mut y_h4) or { panic(err) }
	assert y_h4[0] == math.max_f64

	// Adv R7 M1: 3-D mixed-scale SPD matrix where shift-0 ap_max >= 2^-900 masks subnormal
	// negative curvature in coords 0..1 -> descending shift probe classifies .breakdown;
	// negated negative-definite counterpart classifies .not_spd.
	delta := math.f64_from_bits(u64(1))
	rp3 := [0, 2, 4, 5]
	ci3 := [0, 1, 0, 1, 2]
	va3 := [5.0 * delta, -7.0 * delta, -7.0 * delta, 10.0 * delta, math.ldexp(1.0, -300)]
	va3_neg := [-5.0 * delta, 7.0 * delta, 7.0 * delta, -10.0 * delta, -math.ldexp(1.0, -300)]
	b3 := [math.ldexp(1.0, -500), math.ldexp(83.0 / 128.0, -500), math.ldexp(1.0, -1000)]
	b3_raw := [1.0, 83.0 / 128.0, math.ldexp(1.0, -500)]
	mut x3 := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			rp3.free()
			ci3.free()
			va3.free()
			va3_neg.free()
			b3.free()
			b3_raw.free()
			x3.free()
		}
	}
	mut a3 := sparse.new_csr(3, 3, rp3, ci3, va3, .reject) or { panic(err) }
	defer {
		a3.destroy()
	}
	mut a3_neg := sparse.new_csr(3, 3, rp3, ci3, va3_neg, .reject) or { panic(err) }
	defer {
		a3_neg.destroy()
	}
	cg_cfg_m1 := strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }
	rep_3d_spd := solve_linear_into(&bg, &a3, b3, mut x3, cg_cfg_m1) or { panic(err) }
	assert rep_3d_spd.status == .breakdown
	rep_3d_raw := solve_linear_into(&bg, &a3, b3_raw, mut x3, cg_cfg_m1) or { panic(err) }
	assert rep_3d_raw.status == .breakdown
	rep_3d_neg := solve_linear_into(&bg, &a3_neg, b3, mut x3, cg_cfg_m1) or { panic(err) }
	assert rep_3d_neg.status == .not_spd
}

fn helper_rhs_adv_r8_b1_scalar_cancel(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	big_y := math.ldexp(1.0, 54)
	p := 1.0 - math.ldexp(1.0, -48)
	v := y[0]
	if v <= p {
		dydt[0] = v - p - big_y
	} else if v <= 1.0 {
		s := (v - p) / (1.0 - p)
		dydt[0] = -big_y - 4.0 * s
	} else if v <= 2.0 {
		dydt[0] = -big_y - 4.0 * (2.0 - v)
	} else if v <= 3.0 {
		dydt[0] = -big_y - math.ldexp(v - 2.0, 60)
	} else if v <= 6.0 {
		s := (v - 3.0) / 3.0
		dydt[0] = -big_y - (1.0 - s) * math.ldexp(1.0, 60) - 4.0 * s
	} else if v <= big_y {
		s := (v - 6.0) / (big_y - 6.0)
		dydt[0] = (-big_y - 4.0) + s * 6.0
	} else {
		dydt[0] = 2.0 - big_y
	}
}

fn helper_rhs_adv_r8_h1_const_fastpath(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.f64_from_bits(u64(0x7fc5447f1b5fa999))
}

fn helper_rhs_adv_r8_h2_midpoint_tail(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	k4 := unsafe { *&f64(user_data) }
	if t == 0.0 {
		dydt[0] = math.ldexp(1.0, 1022) - math.ldexp(1.0, 970)
	} else if t < 6.0 {
		if y[0] == 3.0 * (math.ldexp(1.0, 1022) - math.ldexp(1.0, 970)) {
			dydt[0] = math.ldexp(1.0, 1022)
		} else {
			dydt[0] = math.ldexp(1.0, 1021)
		}
	} else {
		dydt[0] = k4
	}
}

fn helper_rhs_rev_r8_h1_2d_1e11(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	dydt[0] = -1e11 * (y[0] - y[1])
	dydt[1] = -y[1] + math.sin(t)
}

fn test_hardening_r9_round8_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R8 B1: continuous piecewise-linear scalar ODE with true g(y) >= 1 - 2^-48 > 0 everywhere,
	// where naive P - Y - (-Y) cancels to 0: exact compensated residual detects +P > 0 -> .breakdown.
	y0_b1 := [math.ldexp(1.0, 54)]
	defer {
		unsafe { y0_b1.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_b1, helper_rhs_adv_r8_b1_scalar_cancel,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   2.0
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Rev R8 H1 pin: 2-D coupled stiff system at lambda = 1e11, t in [0, 3], h = 0.01.
	// Strict residual convergence fails closed (.breakdown) at tol = 1e-8 (below residual floor)
	// and converges all 301 steps at tol = 1e-4 (above residual floor).
	y0_2d := [1.0, 0.0]
	defer {
		unsafe { y0_2d.free() }
	}
	mut p_2d := new_ode_problem(0.0, 3.0, .seconds, y0_2d, helper_rhs_rev_r8_h1_2d_1e11,
		unsafe { nil }) or { panic(err) }
	defer {
		p_2d.destroy()
	}
	ig_2d_tight := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        400
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 1e-8
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_2d_t := ig_2d_tight.solve(&bg, &p_2d) or { panic(err) }
	defer {
		s_2d_t.destroy()
	}
	assert s_2d_t.report().status == .breakdown
	ig_2d_ok := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     0.01
		min_step:         0.01
		max_step:         0.01
		max_steps:        400
		tol:              Tolerance{
			abs_tol: 1e-4
			rel_tol: 1e-4
		}
		newton_max_iters: 20
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_2d_ok := ig_2d_ok.solve(&bg, &p_2d) or { panic(err) }
	defer {
		s_2d_ok.destroy()
	}
	assert s_2d_ok.report().status == .converged && s_2d_ok.report().accepted_steps >= 300

	// Adv R8 H1: RK4 constant-stage shortcut before fast path prevents +Inf when k_sum is finite.
	h_h1 := 6.0185546875
	y0_z := [0.0]
	mut y_out := [0.0]
	defer {
		unsafe {
			y0_z.free()
			y_out.free()
		}
	}
	mut p_h1 := new_ode_problem(0.0, h_h1, .seconds, y0_z, helper_rhs_adv_r8_h1_const_fastpath,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h1.destroy()
	}
	ig_h1 := new_integrator(strict_rk4_config(h_h1, 4) or { panic(err) }) or { panic(err) }
	mut s_h1 := ig_h1.solve(&bg, &p_h1) or { panic(err) }
	defer {
		s_h1.destroy()
	}
	assert s_h1.report().status == .converged
	s_h1.copy_final_state_into(mut y_out) or { panic(err) }
	assert y_out[0] == math.max_f64

	// Adv R8 H2: RK4 exact overflow-midpoint tail (2^1024 - 2^970 - 1 -> max_f64; exact midpoint -> .non_finite).
	k4_neg1 := -1.0
	mut p_h2 := new_ode_problem(0.0, 6.0, .seconds, y0_z, helper_rhs_adv_r8_h2_midpoint_tail,
		unsafe { voidptr(&k4_neg1) }) or { panic(err) }
	defer {
		p_h2.destroy()
	}
	ig_h2 := new_integrator(strict_rk4_config(6.0, 4) or { panic(err) }) or { panic(err) }
	mut s_h2 := ig_h2.solve(&bg, &p_h2) or { panic(err) }
	defer {
		s_h2.destroy()
	}
	assert s_h2.report().status == .converged
	s_h2.copy_final_state_into(mut y_out) or { panic(err) }
	assert y_out[0] == math.max_f64
	k4_zero := 0.0
	mut p_h2_mid := new_ode_problem(0.0, 6.0, .seconds, y0_z, helper_rhs_adv_r8_h2_midpoint_tail,
		unsafe { voidptr(&k4_zero) }) or { panic(err) }
	defer {
		p_h2_mid.destroy()
	}
	mut s_h2_mid := ig_h2.solve(&bg, &p_h2_mid) or { panic(err) }
	defer {
		s_h2_mid.destroy()
	}
	assert s_h2_mid.report().status == .non_finite

	// Adv R8 M1: exact FMA triple-product curvature detects SPD A = 2^-200 * [[0.81, -0.9], [-0.9, 1.0]]
	// even though fl(0.9 * 0.9) == 0.81 cancels SpMV to 0 at every power-of-two shift -> .breakdown;
	// negated -A -> .not_spd.
	rp2 := [0, 2, 4]
	ci2 := [0, 1, 0, 1]
	va2 := [math.ldexp(0.81, -200), math.ldexp(-0.9, -200), math.ldexp(-0.9, -200),
		math.ldexp(1.0, -200)]
	va2_neg := [math.ldexp(-0.81, -200), math.ldexp(0.9, -200), math.ldexp(0.9, -200),
		math.ldexp(-1.0, -200)]
	b2 := [math.ldexp(1.0, -500), math.ldexp(0.9, -500)]
	mut x2 := [0.0, 0.0]
	defer {
		unsafe {
			rp2.free()
			ci2.free()
			va2.free()
			va2_neg.free()
			b2.free()
			x2.free()
		}
	}
	mut a2 := sparse.new_csr(2, 2, rp2, ci2, va2, .reject) or { panic(err) }
	defer {
		a2.destroy()
	}
	mut a2_neg := sparse.new_csr(2, 2, rp2, ci2, va2_neg, .reject) or { panic(err) }
	defer {
		a2_neg.destroy()
	}
	cg_cfg := strict_cg_config(10, Tolerance{
		abs_tol: 1e-200
		rel_tol: 0.0
	}) or { panic(err) }
	rep_m1_spd := solve_linear_into(&bg, &a2, b2, mut x2, cg_cfg) or { panic(err) }
	assert rep_m1_spd.status == .breakdown
	rep_m1_neg := solve_linear_into(&bg, &a2_neg, b2, mut x2, cg_cfg) or { panic(err) }
	assert rep_m1_neg.status == .not_spd
}

fn helper_rhs_adv_r9_b1_const_tiny(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.ldexp(1.0, -970)
}

fn helper_rhs_adv_r9_b2_const_huge(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = math.ldexp(1.0, 1023)
}

fn helper_rhs_adv_r9_h1_overflow_cancel(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	big_a := math.ldexp(1.0, 1023)
	dydt[0] = 0.75 * big_a + 0.25 * math.max(0.0, y[0])
}

fn helper_rhs_adv_r9_h2_above_midpoint(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = user_data
	k1 := math.ldexp(1.0, 1021) - 3.0 * math.ldexp(1.0, 968)
	if t == 0.0 {
		dydt[0] = k1
	} else if t < 12.0 {
		if y[0] == 6.0 * k1 {
			dydt[0] = math.ldexp(1.0, 1021)
		} else {
			dydt[0] = math.ldexp(1.0, 1020)
		}
	} else {
		dydt[0] = 3.0 * math.ldexp(1.0, 967)
	}
}

fn test_hardening_r10_adv_round9_counterexamples() {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	// Adv R9 B1: small-product subnormal residual (-2^-1030 vs abs_tol 2^-1040) -> .breakdown.
	y0_b1 := [math.ldexp(1.0, -1030)]
	defer {
		unsafe { y0_b1.free() }
	}
	mut p_b1 := new_ode_problem(0.0, 1.0, .seconds, y0_b1, helper_rhs_adv_r9_b1_const_tiny,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b1.destroy()
	}
	ig_b1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: math.ldexp(1.0, -1040)
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b1 := ig_b1.solve(&bg, &p_b1) or { panic(err) }
	defer {
		s_b1.destroy()
	}
	assert s_b1.report().status == .breakdown

	// Adv R9 B2: huge-plus-subnormal exact residual (2^1023 - 2*delta - 2^1023 = -2*delta > delta) -> .breakdown.
	delta := math.f64_from_bits(u64(1))
	y0_b2 := [2.0 * delta]
	defer {
		unsafe { y0_b2.free() }
	}
	mut p_b2 := new_ode_problem(0.0, 1.0, .seconds, y0_b2, helper_rhs_adv_r9_b2_const_huge,
		unsafe { nil }) or { panic(err) }
	defer {
		p_b2.destroy()
	}
	ig_b2 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     1.0
		min_step:         1.0
		max_step:         1.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: delta
			rel_tol: 0.0
		}
		newton_max_iters: 4
		newton_fd_step:   1e-7
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_b2 := ig_b2.solve(&bg, &p_b2) or { panic(err) }
	defer {
		s_b2.destroy()
	}
	assert s_b2.report().status == .breakdown

	// Adv R9 H1: exact representable root y = A where h*f = 2*A overflows but A - (-A) - 2*A == 0 -> .converged.
	big_a := math.ldexp(1.0, 1023)
	y0_h1 := [-big_a]
	mut y_h1 := [0.0]
	defer {
		unsafe {
			y0_h1.free()
			y_h1.free()
		}
	}
	mut p_h1 := new_ode_problem(0.0, 2.0, .seconds, y0_h1, helper_rhs_adv_r9_h1_overflow_cancel,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h1.destroy()
	}
	ig_h1 := new_integrator(IntegratorConfig{
		method:           .implicit_euler
		initial_step:     2.0
		min_step:         2.0
		max_step:         2.0
		max_steps:        4
		tol:              Tolerance{
			abs_tol: 1e-8
			rel_tol: 0.0
		}
		newton_max_iters: 6
		newton_fd_step:   math.ldexp(1.0, -20)
		nan_policy:       .reject
	}) or { panic(err) }
	mut s_h1 := ig_h1.solve(&bg, &p_h1) or { panic(err) }
	defer {
		s_h1.destroy()
	}
	assert s_h1.report().status == .converged
	s_h1.copy_final_state_into(mut y_h1) or { panic(err) }
	assert y_h1[0] == big_a

	// Adv R9 H2: RK4 exact increment 2^1024 - 2^970 + 2^968 (above overflow midpoint) -> .non_finite.
	y0_z := [0.0]
	defer {
		unsafe { y0_z.free() }
	}
	mut p_h2 := new_ode_problem(0.0, 12.0, .seconds, y0_z, helper_rhs_adv_r9_h2_above_midpoint,
		unsafe { nil }) or { panic(err) }
	defer {
		p_h2.destroy()
	}
	ig_h2 := new_integrator(strict_rk4_config(12.0, 4) or { panic(err) }) or { panic(err) }
	mut s_h2 := ig_h2.solve(&bg, &p_h2) or { panic(err) }
	defer {
		s_h2.destroy()
	}
	assert s_h2.report().status == .non_finite
}
