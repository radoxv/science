module main

import base.context as bctx
import base.errors
import drift_v
import math
import science.solvers
import science.sparse
import x.json2

fn decode_f64_list_solvers(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn decode_f64_when_solvers(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	val := ctx.when_any(case_id, key)!
	return match val {
		f64 { val }
		i64 { f64(val) }
		int { f64(val) }
		else { error('when."${key}" is not numeric') }
	}
}

fn snap_within_tol(v f64, tol f64) f64 {
	r := math.round(v)
	if math.abs(v - r) <= tol {
		return r
	}
	return v
}

fn bits_fingerprint_solvers(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		parts << '0x${math.f64_bits(v):016x}'
	}
	return parts.join(',')
}

fn status_name_solvers(st solvers.SolveStatus) string {
	return match st {
		.unset { 'unset' }
		.converged { 'converged' }
		.max_iterations { 'max_iterations' }
		.max_steps { 'max_steps' }
		.step_underflow { 'step_underflow' }
		.stagnated { 'stagnated' }
		.breakdown { 'breakdown' }
		.singular { 'singular' }
		.not_spd { 'not_spd' }
		.canceled { 'canceled' }
		.deadline_exceeded { 'deadline_exceeded' }
		.non_finite { 'non_finite' }
	}
}

fn drift_ode_exp(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -y[0]
}

fn drift_ode_harmonic(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = y[1]
	dydt[1] = -y[0]
}

fn drift_ode_stiff(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -1000.0 * y[0]
}

fn drift_ode_fail(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = dydt
	_ = user_data
	return errors.new_literal(999, .unavailable, 'boom')
}

fn drift_ode_zero(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = y
	_ = user_data
	dydt[0] = 0.0
}

fn drift_poisson_zero(x f64, user_data voidptr) !f64 {
	_ = x
	_ = user_data
	return 0.0
}

fn drift_constrained_kkt(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	s := unsafe { &[]f64(user_data) }
	d0 := x[0] - (*s)[0]
	d1 := x[1] - (*s)[1]
	grad_f[0] = 2.0 * d0
	grad_f[1] = 2.0 * d1
	c_vals[0] = x[0] + x[1] - (*s)[2]
	c_jac[0] = 1.0
	c_jac[1] = 1.0
	return d0 * d0 + d1 * d1
}

fn drift_clock_200(user_data voidptr) u64 {
	_ = user_data
	return 200
}

fn run_solvers_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut int_out := 0
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	mut observed_writes := []string{}
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	mut bg := bctx.background()
	defer {
		bg.destroy()
	}

	match op {
		'cg_spd' {
			tol_v := decode_f64_when_solvers(ctx, case_id, 'float_tol')!
			sa := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_solvers(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 2, 4]
			ci := [0, 1, 0, 1]
			mut dst := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(2, 2, rp, ci, sa, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_solvers(dst)
			cfg := solvers.strict_cg_config(50, solvers.Tolerance{
				abs_tol: tol_v
				rel_tol: tol_v
			})!
			rep := solvers.solve_linear_into(&bg, &a, sb, mut dst, cfg)!
			frame_after = bits_fingerprint_solvers(dst)
			text_out = status_name_solvers(rep.status)
			bool_out = rep.has_solution() && rep.residual_l2 <= tol_v
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
			observed_writes = ['dst']
		}
		'cg_non_spd_and_rollback' {
			s0 := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			rp := [0, 2, 4]
			ci := [0, 1, 0, 1]
			va_indef := [1.0, 0.0, 0.0, -2.0]
			va_spd := [4.0, 1.0, 1.0, 3.0]
			b := [6.0, 7.0]
			mut dst1 := [s0[0], s0[1]]
			mut dst2 := [s0[0], s0[1]]
			defer {
				unsafe {
					s0.free()
					rp.free()
					ci.free()
					va_indef.free()
					va_spd.free()
					b.free()
					dst1.free()
					dst2.free()
				}
			}
			mut a_indef := sparse.new_csr(2, 2, rp, ci, va_indef, .reject)!
			mut a_spd := sparse.new_csr(2, 2, rp, ci, va_spd, .reject)!
			defer {
				a_indef.destroy()
				a_spd.destroy()
			}
			cfg_indef := solvers.strict_cg_config(20, solvers.Tolerance{
				abs_tol: 1e-12
				rel_tol: 1e-12
			})!
			rep1 := solvers.solve_linear_into(&bg, &a_indef, b, mut dst1, cfg_indef)!
			cfg_cap := solvers.LinearSolveConfig{
				method:             .cg
				max_iters:          1
				restart_dim:        0
				tol:                solvers.Tolerance{
					abs_tol: 1e-15
					rel_tol: 1e-15
				}
				fp_mode:            .strict
				nan_policy:         .reject
				alias_policy:       .forbid_overlap
				initial_guess_mode: .from_dst
			}
			rep2 := solvers.solve_linear_into(&bg, &a_spd, b, mut dst2, cfg_cap)!
			s_indef := status_name_solvers(rep1.status)
			s_cap := status_name_solvers(rep2.status)
			text_out = 'indef=${s_indef}|cap=${s_cap}'
			unsafe {
				s_indef.free()
				s_cap.free()
			}
			items = []f64{cap: 4}
			items << dst1[0]
			items << dst1[1]
			items << dst2[0]
			items << dst2[1]
		}
		'bicgstab_nonsym' {
			tol_v := decode_f64_when_solvers(ctx, case_id, 'float_tol')!
			sa := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_solvers(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 2, 4]
			ci := [0, 1, 0, 1]
			mut dst := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(2, 2, rp, ci, sa, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_solvers(dst)
			cfg := solvers.strict_bicgstab_config(50, solvers.Tolerance{
				abs_tol: tol_v
				rel_tol: tol_v
			})!
			rep := solvers.solve_linear_into(&bg, &a, sb, mut dst, cfg)!
			frame_after = bits_fingerprint_solvers(dst)
			text_out = status_name_solvers(rep.status)
			items = []f64{cap: 2}
			items << snap_within_tol(dst[0], tol_v)
			items << snap_within_tol(dst[1], tol_v)
			observed_writes = ['dst']
		}
		'gmres_precond' {
			rdim := int(ctx.when_int(case_id, 'int_arg')!)
			tol_v := decode_f64_when_solvers(ctx, case_id, 'float_tol')!
			sa := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_solvers(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 3, 6, 9]
			ci := [0, 1, 2, 0, 1, 2, 0, 1, 2]
			mut dst := [0.0, 0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(3, 3, rp, ci, sa, .reject)!
			mut p := sparse.new_preconditioner(&a, sparse.strict_ilu0_config(1e-12)!)!
			defer {
				a.destroy()
				p.destroy()
			}
			frame_before = bits_fingerprint_solvers(dst)
			cfg := solvers.strict_gmres_config(20, rdim, solvers.Tolerance{
				abs_tol: tol_v
				rel_tol: tol_v
			})!
			solver := solvers.new_linear_solver(cfg)!
			rep := solver.solve_preconditioned_into(&bg, &a, &p, sb, mut dst)!
			frame_after = bits_fingerprint_solvers(dst)
			text_out = status_name_solvers(rep.status)
			items = []f64{cap: 3}
			items << snap_within_tol(dst[0], tol_v)
			items << snap_within_tol(dst[1], tol_v)
			items << snap_within_tol(dst[2], tol_v)
			observed_writes = ['dst']
		}
		'rk4_clipped_and_order' {
			t_end := decode_f64_when_solvers(ctx, case_id, 'float_input')!
			step := decode_f64_when_solvers(ctx, case_id, 'float_arg')!
			y0 := [1.0]
			mut y_out := [0.0]
			defer {
				unsafe {
					y0.free()
					y_out.free()
				}
			}
			mut prob := solvers.new_ode_problem(0.0, t_end, .seconds, y0, drift_ode_exp, unsafe { nil })!
			defer {
				prob.destroy()
			}
			cfg := solvers.IntegratorConfig{
				method:            .rk4
				initial_step:      step
				min_step:          step
				max_step:          step
				max_steps:         100
				tol:               solvers.Tolerance{}
				record_trajectory: true
				max_saved_points:  16
				nan_policy:        .reject
			}
			ig := solvers.new_integrator(cfg)!
			mut sol := ig.solve(&bg, &prob)!
			defer {
				sol.destroy()
			}
			int_out = sol.point_count()

			// 4th-order ratio on [0, 1.0] with h = 0.25 vs h/2 = 0.125
			mut prob_ord := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, drift_ode_exp, unsafe { nil })!
			defer {
				prob_ord.destroy()
			}
			ig_h := solvers.new_integrator(solvers.strict_rk4_config(0.25, 100)!)!
			ig_h2 := solvers.new_integrator(solvers.strict_rk4_config(0.125, 100)!)!
			mut s1 := ig_h.solve(&bg, &prob_ord)!
			mut s2 := ig_h2.solve(&bg, &prob_ord)!
			defer {
				s1.destroy()
				s2.destroy()
			}
			exact := math.exp(-1.0)
			s1.copy_final_state_into(mut y_out)!
			e1 := math.abs(y_out[0] - exact)
			s2.copy_final_state_into(mut y_out)!
			e2 := math.abs(y_out[0] - exact)
			bool_out = (e1 / e2) > 14.0 && math.abs(sol.report().final_time - t_end) < 1e-15
			mut prob_clip := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, drift_ode_zero,
				unsafe { nil })!
			defer {
				prob_clip.destroy()
			}
			ig_clip := solvers.new_integrator(solvers.strict_rk4_config(0.75, 10)!)!
			mut sol_clip := ig_clip.solve(&bg, &prob_clip)!
			defer {
				sol_clip.destroy()
			}
			mut clip_y := [0.0]
			defer {
				unsafe { clip_y.free() }
			}
			sol_clip.copy_final_state_into(mut clip_y)!
			items = []f64{cap: 3}
			items << sol_clip.report().final_time
			items << sol_clip.report().final_step
			items << clip_y[0]
		}
		'rk45_adaptive' {
			tol_v := decode_f64_when_solvers(ctx, case_id, 'float_tol')!
			y0 := [1.0, 0.0]
			mut y_out := [0.0, 0.0]
			defer {
				unsafe {
					y0.free()
					y_out.free()
				}
			}
			mut prob := solvers.new_ode_problem(0.0, 2.0 * math.pi, .dimensionless, y0,
				drift_ode_harmonic, unsafe { nil })!
			defer {
				prob.destroy()
			}
			cfg := solvers.strict_rk45_config(0.1, 1e-7, 0.5, 5000, solvers.Tolerance{
				abs_tol: tol_v
				rel_tol: tol_v
			})!
			ig := solvers.new_integrator(cfg)!
			mut sol := ig.solve(&bg, &prob)!
			defer {
				sol.destroy()
			}
			sol.copy_final_state_into(mut y_out)!
			energy := y_out[0] * y_out[0] + y_out[1] * y_out[1]
			text_out = status_name_solvers(sol.report().status)
			bool_out = math.abs(energy - 1.0) < 1e-6 && math.abs(y_out[0] - 1.0) < 1e-5
			int_out = if sol.report().accepted_steps > 0
				&& sol.report().evaluations >= 6 * sol.report().accepted_steps {
				1
			} else {
				0
			}
		}
		'implicit_stiff' {
			step := decode_f64_when_solvers(ctx, case_id, 'float_input')!
			t_end := decode_f64_when_solvers(ctx, case_id, 'float_arg')!
			y0 := [1.0]
			mut y_out := [0.0]
			defer {
				unsafe {
					y0.free()
					y_out.free()
				}
			}
			mut prob := solvers.new_ode_problem(0.0, t_end, .seconds, y0, drift_ode_stiff, unsafe { nil })!
			defer {
				prob.destroy()
			}
			cfg := solvers.strict_implicit_euler_config(step, 100, solvers.Tolerance{
				abs_tol: 1e-12
				rel_tol: 1e-12
			})!
			ig := solvers.new_integrator(cfg)!
			mut sol := ig.solve(&bg, &prob)!
			defer {
				sol.destroy()
			}
			sol.copy_final_state_into(mut y_out)!
			text_out = status_name_solvers(sol.report().status)
			int_out = sol.report().accepted_steps
			bool_out = math.abs(y_out[0] - 1.0 / 2601.0) < 1e-10
		}
		'poisson_1d_boundary_and_overflow' {
			sa := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			prob := solvers.Poisson1dProblem{
				x0:             sa[0]
				x1:             sa[1]
				u_left:         sa[2]
				u_right:        sa[3]
				interior_nodes: 1
				rhs:            drift_poisson_zero
				user_data:      unsafe { nil }
			}
			lcfg := solvers.strict_cg_config(50, solvers.Tolerance{
				abs_tol: 1e-12
				rel_tol: 1e-12
			})!
			mut sol := solvers.solve_poisson_1d(&bg, prob, lcfg)!
			defer {
				sol.destroy()
			}
			mut xs := [0.0, 0.0, 0.0]
			mut us := [0.0, 0.0, 0.0]
			defer {
				unsafe {
					xs.free()
					us.free()
				}
			}
			sol.copy_values_into(mut xs, mut us)!
			items = []f64{cap: 3}
			items << us[0]
			items << us[1]
			items << us[2]

			prob_ovf := solvers.Poisson1dProblem{
				x0:             0.0
				x1:             1.0
				u_left:         0.0
				u_right:        0.0
				interior_nodes: max_int
				rhs:            drift_poisson_zero
				user_data:      unsafe { nil }
			}
			mut ovf_code := ''
			if _ := prob_ovf.validate() {
			} else {
				ovf_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'ovf=${ovf_code}'
			unsafe { ovf_code.free() }
		}
		'constrained_kkt' {
			sa := decode_f64_list_solvers(ctx.when_any(case_id, 'samples')!)!
			tol_v := decode_f64_when_solvers(ctx, case_id, 'float_tol')!
			lo := [-10.0, -10.0]
			hi := [10.0, 10.0]
			rels := [solvers.ConstraintRelation.eq]
			x0 := [0.0, 0.0]
			mut xp := [0.0, 0.0]
			mut lam := [0.0]
			defer {
				unsafe {
					sa.free()
					lo.free()
					hi.free()
					rels.free()
					x0.free()
					xp.free()
					lam.free()
				}
			}
			mut prob := solvers.new_constrained_problem(lo, hi, rels, drift_constrained_kkt,
				voidptr(&sa))!
			defer {
				prob.destroy()
			}
			cfg := solvers.ConstrainedConfig{
				max_outer_iters: 30
				initial_penalty: 10.0
				penalty_scale:   5.0
				max_penalty:     1e8
				constraint_tol:  solvers.Tolerance{
					abs_tol: 1e-14
					rel_tol: 1e-14
				}
				inner_method:    .gradient_descent
				inner_max_iters: 400
				inner_max_evals: 2000
				inner_grad_tol:  1e-14
				nan_policy:      .reject
			}
			mut sol := solvers.solve_constrained(&bg, &prob, x0, cfg)!
			defer {
				sol.destroy()
			}
			sol.copy_primal_into(mut xp)!
			sol.copy_multipliers_into(mut lam)!
			text_out = status_name_solvers(sol.report().status)
			items = []f64{cap: 3}
			items << snap_within_tol(xp[0], tol_v)
			items << snap_within_tol(xp[1], tol_v)
			items << snap_within_tol(lam[0], tol_v)
		}
		'solver_canceled_and_deadline' {
			mut cctx, mut cancel := bctx.with_cancel_bounded(mut bg, 4, 4)!
			defer {
				cctx.destroy()
				cancel.close()
			}
			cancel.cancel()

			rp := [0, 1]
			ci := [0]
			va := [2.0]
			b := [4.0]
			mut dst := [0.0]
			y0 := [1.0]
			lo := [-5.0]
			hi := [5.0]
			rels := [solvers.ConstraintRelation.eq]
			x0 := [0.0]
			sa_c := [2.0, 2.0, 2.0]
			defer {
				unsafe {
					rp.free()
					ci.free()
					va.free()
					b.free()
					dst.free()
					y0.free()
					lo.free()
					hi.free()
					rels.free()
					x0.free()
					sa_c.free()
				}
			}
			mut a := sparse.new_csr(1, 1, rp, ci, va, .reject)!
			defer {
				a.destroy()
			}
			lcfg := solvers.strict_cg_config(10, solvers.Tolerance{
				abs_tol: 1e-10
				rel_tol: 1e-10
			})!
			rep_lin := solvers.solve_linear_into(&cctx, &a, b, mut dst, lcfg)!

			mut oprob := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, drift_ode_exp, unsafe { nil })!
			defer {
				oprob.destroy()
			}
			ig := solvers.new_integrator(solvers.strict_rk4_config(0.1, 20)!)!
			mut osol := ig.solve(&cctx, &oprob)!
			defer {
				osol.destroy()
			}

			lo2 := [-5.0, -5.0]
			hi2 := [5.0, 5.0]
			x02 := [0.0, 0.0]
			defer {
				unsafe {
					lo2.free()
					hi2.free()
					x02.free()
				}
			}
			mut cprob := solvers.new_constrained_problem(lo2, hi2, rels, drift_constrained_kkt,
				voidptr(&sa_c))!
			defer {
				cprob.destroy()
			}
			ccfg := solvers.strict_constrained_config(10, solvers.Tolerance{
				abs_tol: 1e-6
				rel_tol: 1e-6
			})!
			mut csol := solvers.solve_constrained(&cctx, &cprob, x02, ccfg)!
			defer {
				csol.destroy()
			}

			clk := bctx.new_monotonic_source(drift_clock_200, unsafe { nil }, 1)!
			mut clk_bg := bctx.background_with_clock(clk)!
			defer {
				clk_bg.destroy()
			}
			mut dctx, mut dcancel := bctx.with_deadline_bounded(mut clk_bg, 100, 4, 4)!
			defer {
				dctx.destroy()
				dcancel.close()
			}
			rep_dl := solvers.solve_linear_into(&dctx, &a, b, mut dst, lcfg)!

			s_lin := status_name_solvers(rep_lin.status)
			s_ode := status_name_solvers(osol.report().status)
			s_opt := status_name_solvers(csol.report().status)
			s_dl := status_name_solvers(rep_dl.status)
			text_out = 'linear=${s_lin}|ode=${s_ode}|opt=${s_opt}|deadline=${s_dl}'
			unsafe {
				s_lin.free()
				s_ode.free()
				s_opt.free()
				s_dl.free()
			}
		}
		'solvers_zero_and_unset' {
			mut lcfg_code := ''
			if _ := (solvers.LinearSolveConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				lcfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut icfg_code := ''
			if _ := (solvers.IntegratorConfig{}).validate() {
			} else {
				icfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut tol_code := ''
			if _ := (solvers.Tolerance{}).validate() {
			} else {
				tol_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			rp := [0, 1]
			ci := [0]
			va := [1.0]
			b := [1.0]
			mut dst := [0.0]
			y0 := [1.0]
			defer {
				unsafe {
					rp.free()
					ci.free()
					va.free()
					b.free()
					dst.free()
					y0.free()
				}
			}
			mut a := sparse.new_csr(1, 1, rp, ci, va, .reject)!
			defer {
				a.destroy()
			}
			z_ls := solvers.LinearSolver{}
			if _ := z_ls.solve_into(&bg, &a, b, mut dst) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut ovlp_code := ''
			ls_ok := solvers.new_linear_solver(solvers.strict_cg_config(10, solvers.Tolerance{
				abs_tol: 1e-10
				rel_tol: 1e-10
			})!)!
			if _ := ls_ok.solve_into(&bg, &a, dst, mut dst) {
			} else {
				ovlp_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nilcb_code := ''
			if mut _ := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, unsafe { nil },
				unsafe { nil })
			{
			} else {
				nilcb_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nosol_code := ''
			mut prob_ok := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, drift_ode_exp,
				unsafe { nil })!
			defer {
				prob_ok.destroy()
			}
			ig_cap := solvers.new_integrator(solvers.strict_rk4_config(0.01, 1)!)!
			mut sol_cap := ig_cap.solve(&bg, &prob_ok)!
			defer {
				sol_cap.destroy()
			}
			mut y_out := [0.0]
			defer {
				unsafe { y_out.free() }
			}
			if _ := sol_cap.copy_final_state_into(mut y_out) {
			} else {
				nosol_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cb_code := ''
			mut prob_fail := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, drift_ode_fail,
				unsafe { nil })!
			defer {
				prob_fail.destroy()
			}
			if mut _ := ig_cap.solve(&bg, &prob_fail) {
			} else {
				cb_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut back_code := ''
			if mut _ := solvers.new_ode_problem(1.0, 0.0, .seconds, y0, drift_ode_exp,
				unsafe { nil })
			{
			} else {
				back_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'lcfg=${lcfg_code}|icfg=${icfg_code}|tol=${tol_code}|uninit=${uninit_code}|ovlp=${ovlp_code}|nilcb=${nilcb_code}|nosol=${nosol_code}|cb=${cb_code}|back=${back_code}'
			unsafe {
				lcfg_code.free()
				icfg_code.free()
				tol_code.free()
				uninit_code.free()
				ovlp_code.free()
				nilcb_code.free()
				nosol_code.free()
				cb_code.free()
				back_code.free()
			}
		}
		else {
			return error('unsupported science-solvers operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(frame_before)
	dst_frame['after'] = json2.Any(frame_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			dst_frame.free()
			frame_map.free()
			frame_json.free()
		}
	}
	ctx.check_frame(case_id, frame_json)!

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_json)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			items_json.free()
			obs_map.free()
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_science_solvers_contract() ! {
	cases := [
		'cg-spd-converges-with-exact-solution',
		'cg-not-spd-and-max-iters-from-dst-rollback',
		'bicgstab-nonsymmetric-converges-exact',
		'gmres-restarted-preconditioned-converges-exact',
		'rk4-clipped-final-step-and-fourth-order',
		'rk45-adaptive-harmonic-error-control',
		'implicit-euler-stiff-amplification-factor',
		'poisson-1d-nonzero-boundary-and-overflow',
		'constrained-augmented-lagrangian-kkt',
		'cooperative-cancellation-and-deadline',
		'unset-policy-invalid-tolerance-overlap-and-zero-value-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'science-solvers'
		test:     'tools.drift.tests.science_solvers_drift_test#test_science_solvers_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_solvers_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
