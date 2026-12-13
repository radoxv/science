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
