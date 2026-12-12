module main

import base.context as bctx
import base.errors
import math
import science.solvers

fn exp_decay_rhs(t f64, y []f64, mut dydt []f64, user_data voidptr) ! {
	_ = t
	_ = user_data
	dydt[0] = -y[0]
}

fn poisson_rhs(x f64, user_data voidptr) !f64 {
	_ = user_data
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn quad_constrained_eval(x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64 {
	_ = user_data
	// min (x0 - 2)^2 + (x1 - 2)^2 s.t. x0 + x1 - 2 == 0 => optimum (1, 1)
	dx0 := x[0] - 2.0
	dx1 := x[1] - 2.0
	grad_f[0] = 2.0 * dx0
	grad_f[1] = 2.0 * dx1
	c_vals[0] = x[0] + x[1] - 2.0
	c_jac[0] = 1.0
	c_jac[1] = 1.0
	return dx0 * dx0 + dx1 * dx1
}

fn run() ! {
	ctx := bctx.background()
	y0 := [1.0]
	defer {
		unsafe { y0.free() }
	}
	mut ode := solvers.new_ode_problem(0.0, 1.0, .seconds, y0, exp_decay_rhs, unsafe { nil })!
	defer {
		ode.destroy()
	}
	ig := solvers.new_integrator(solvers.strict_rk45_config(0.1, 1e-6, 0.5, 500, solvers.Tolerance{
		abs_tol: 1e-9
		rel_tol: 1e-9
	})!)!
	mut ode_sol := ig.solve(&ctx, &ode)!
	defer {
		ode_sol.destroy()
	}
	assert ode_sol.report().status == .converged

	bvp := solvers.Poisson1dProblem{
		x0:             0.0
		x1:             1.0
		u_left:         0.0
		u_right:        0.0
		interior_nodes: 15
		rhs:            poisson_rhs
		user_data:      unsafe { nil }
	}
	lcfg := solvers.strict_cg_config(200, solvers.Tolerance{
		abs_tol: 1e-11
		rel_tol: 1e-11
	})!
	mut bvp_sol := solvers.solve_poisson_1d(&ctx, bvp, lcfg)!
	defer {
		bvp_sol.destroy()
	}
	assert bvp_sol.report().status == .converged

	lo := [-10.0, -10.0]
	hi := [10.0, 10.0]
	rels := [solvers.ConstraintRelation.eq]
	x0 := [0.0, 0.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			rels.free()
			x0.free()
		}
	}
	mut cprob := solvers.new_constrained_problem(lo, hi, rels, quad_constrained_eval,
		unsafe { nil })!
	defer {
		cprob.destroy()
	}
	ccfg := solvers.strict_constrained_config(20, solvers.Tolerance{
		abs_tol: 1e-6
		rel_tol: 1e-6
	})!
	mut csol := solvers.solve_constrained(&ctx, &cprob, x0, ccfg)!
	defer {
		csol.destroy()
	}
	assert csol.report().status == .converged
	println('solvers example: ode_steps=${ode_sol.report().accepted_steps} bvp_iters=${bvp_sol.report().iterations} opt_iters=${csol.report().iterations}')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('solvers example failed')
		exit(1)
	}
}
