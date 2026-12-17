module solvers

import base.context as bctx
import base.errors
import kernels
import linalg.optimize
import math
import memory

// ConstraintRelation selects an equality (`c(x) == 0`) or inequality (`c(x) <= 0`)
// constraint relation. Zero value `.unset` fails closed.
pub enum ConstraintRelation {
	unset
	eq
	le
}

// ConstrainedEvalFn evaluates objective `f(x)`, writes `grad_f` (len n), writes
// constraint values `c_vals` (len m), and writes row-major constraint Jacobian
// `c_jac` (len m * n, where `c_jac[i*n + j] = d c_i / d x_j`).
pub type ConstrainedEvalFn = fn (x []f64, mut grad_f []f64, mut c_vals []f64, mut c_jac []f64, user_data voidptr) !f64

// ConstrainedProblem owns a smooth box- and nonlinearly-constrained optimization
// problem `min_{l <= x <= u} f(x)` subject to `c_i(x) == 0` or `c_i(x) <= 0`.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct ConstrainedProblem {
mut:
	n_vars      int
	n_cons      int
	lowers      memory.Buffer[f64]
	uppers      memory.Buffer[f64]
	relations   memory.Buffer[ConstraintRelation]
	eval_fn     ConstrainedEvalFn = unsafe { nil }
	user_data   voidptr
	initialized bool
}

// new_constrained_problem constructs a validated ConstrainedProblem with box bounds
// `[lower, upper]` and at least one explicit constraint relation (`relations.len > 0`;
// empty `relations` fails closed with `err_invalid_problem` — use `linalg.optimize` directly
// for box-only problems).
pub fn new_constrained_problem(lower []f64, upper []f64, relations []ConstraintRelation, eval_fn ConstrainedEvalFn, user_data voidptr) !ConstrainedProblem {
	if eval_fn == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'constrained eval_fn cannot be nil')
	}
	if lower.len == 0 || relations.len == 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'constrained problem requires positive variables and constraints')
	}
	if lower.len != upper.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'lower and upper bounds length mismatch')
	}
	for i := 0; i < lower.len; i++ {
		li := lower[i]
		ui := upper[i]
		if math.is_nan(li) || math.is_nan(ui) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'box bounds cannot be NaN')
		}
		if li == math.inf(1) || ui == math.inf(-1) || li > ui {
			return errors.new_literal(err_invalid_problem, .invalid_input, 'invalid box bounds')
		}
	}
	for rel in relations {
		if rel == .unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset constraint relation')
		}
	}
	mut lowers := alloc_buf[f64](lower.len)!
	mut ok := false
	defer {
		if !ok {
			lowers.destroy()
		}
	}
	mut uppers := alloc_buf[f64](upper.len)!
	defer {
		if !ok {
			uppers.destroy()
		}
	}
	mut rels := alloc_buf[ConstraintRelation](relations.len)!
	defer {
		if !ok {
			rels.destroy()
		}
	}
	for i := 0; i < lower.len; i++ {
		lowers.set(i, lower[i]) or { return map_alloc_error(err) }
		uppers.set(i, upper[i]) or { return map_alloc_error(err) }
	}
	for i := 0; i < relations.len; i++ {
		rels.set(i, relations[i]) or { return map_alloc_error(err) }
	}
	ok = true
	return ConstrainedProblem{
		n_vars:      lower.len
		n_cons:      relations.len
		lowers:      lowers
		uppers:      uppers
		relations:   rels
		eval_fn:     eval_fn
		user_data:   user_data
		initialized: true
	}
}

// is_valid reports whether p holds a live initialized ConstrainedProblem.
pub fn (p &ConstrainedProblem) is_valid() bool {
	return p.initialized && p.n_vars > 0 && p.n_cons > 0 && p.eval_fn != unsafe { nil }
}

// var_count returns the decision variable dimension `n` (0 if uninitialized).
pub fn (p &ConstrainedProblem) var_count() int {
	return if p.is_valid() { p.n_vars } else { 0 }
}

// constraint_count returns the constraint count `m` (0 if uninitialized).
pub fn (p &ConstrainedProblem) constraint_count() int {
	return if p.is_valid() { p.n_cons } else { 0 }
}

// destroy releases all owned buffers idempotently.
pub fn (mut p ConstrainedProblem) destroy() {
	p.lowers.destroy()
	p.uppers.destroy()
	p.relations.destroy()
	p = ConstrainedProblem{}
}

// ConstrainedConfig configures the outer Augmented Lagrangian loop and inner
// `linalg.optimize` box-constrained subproblem solver. Zero value fails closed.
pub struct ConstrainedConfig {
pub:
	max_outer_iters int
	initial_penalty f64
	penalty_scale   f64
	max_penalty     f64
	constraint_tol  Tolerance
	inner_method    optimize.ContinuousMethod
	inner_max_iters int
	inner_max_evals int
	inner_grad_tol  f64
	nan_policy      kernels.NanPolicy
}

// validate verifies all outer penalty schedules, tolerances, and inner solver policies.
pub fn (c ConstrainedConfig) validate() ! {
	if c.inner_method == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset inner_method or nan_policy in ConstrainedConfig')
	}
	if c.max_outer_iters <= 0 || c.inner_max_iters <= 0 || c.inner_max_evals <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'iteration and evaluation budgets must be positive')
	}
	if !math.is_finite(c.initial_penalty) || c.initial_penalty <= 0.0
		|| !math.is_finite(c.penalty_scale) || c.penalty_scale <= 1.0
		|| !math.is_finite(c.max_penalty) || c.max_penalty < c.initial_penalty {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid penalty schedule in ConstrainedConfig')
	}
	if !math.is_finite(c.inner_grad_tol) || c.inner_grad_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'inner_grad_tol must be finite and positive')
	}
	c.constraint_tol.validate()!
}

// strict_constrained_config returns a validated Augmented Lagrangian preset
// (`initial_penalty = 10.0`, `penalty_scale = 5.0`, `max_penalty = 1e8`,
// `inner_method = .gradient_descent`, `inner_max_iters = 400`,
// `inner_max_evals = 2000`, `inner_grad_tol = 1e-9`, `nan_policy = .reject`).
// Inner subproblems use `step_tol = 1e-12`, `armijo_c1 = 1e-4`,
// `backtrack_ratio = 0.5`, `initial_step = 1.0`,
// `approx_grad_tol = max(inner_grad_tol, 1e-2)`, `history_size = 10` (for `.lbfgs`),
// and outer KKT tolerance `max(inner_grad_tol * 1000.0, constraint_tol.abs_tol)`.
pub fn strict_constrained_config(max_outer_iters int, tol Tolerance) !ConstrainedConfig {
	cfg := ConstrainedConfig{
		max_outer_iters: max_outer_iters
		initial_penalty: 10.0
		penalty_scale:   5.0
		max_penalty:     1e8
		constraint_tol:  tol
		inner_method:    .gradient_descent
		inner_max_iters: 400
		inner_max_evals: 2000
		inner_grad_tol:  1e-9
		nan_policy:      .reject
	}
	cfg.validate()!
	return cfg
}

// ConstrainedSolution owns the outcome, primal point, objective value, and
// Lagrange multipliers of an Augmented Lagrangian solve.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct ConstrainedSolution {
mut:
	rep         SolveReport
	n_vars      int
	n_cons      int
	obj_val     f64
	x_buf       memory.Buffer[f64]
	lambda_buf  memory.Buffer[f64]
	has_bufs    bool
	initialized bool
}

// is_valid reports whether s holds a live ConstrainedSolution.
pub fn (s &ConstrainedSolution) is_valid() bool {
	return s.initialized && s.rep.status != .unset
}

// report returns the SolveReport for s.
pub fn (s &ConstrainedSolution) report() SolveReport {
	return if s.is_valid() { s.rep } else { SolveReport{} }
}

// objective returns the objective value at the primal solution, or none if not converged.
pub fn (s &ConstrainedSolution) objective() ?f64 {
	if !s.is_valid() || !s.rep.has_solution() {
		return none
	}
	return s.obj_val
}

// copy_primal_into copies the primal vector into dst when `report().has_solution()`.
pub fn (s &ConstrainedSolution) copy_primal_into(mut dst []f64) !int {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained solution')
	}
	if !s.rep.has_solution() || !s.has_bufs {
		return errors.new_literal(err_no_solution, .invalid_input, 'constrained solve did not converge')
	}
	if dst.len != s.n_vars {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'primal destination length mismatch')
	}
	for i := 0; i < s.n_vars; i++ {
		dst[i] = s.x_buf.at(i) or { return map_alloc_error(err) }
	}
	return s.n_vars
}

// copy_multipliers_into copies the Lagrange multipliers into dst when `report().has_solution()`.
pub fn (s &ConstrainedSolution) copy_multipliers_into(mut dst []f64) !int {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained solution')
	}
	if !s.rep.has_solution() || !s.has_bufs {
		return errors.new_literal(err_no_solution, .invalid_input, 'constrained solve did not converge')
	}
	if dst.len != s.n_cons {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'multipliers destination length mismatch')
	}
	for i := 0; i < s.n_cons; i++ {
		dst[i] = s.lambda_buf.at(i) or { return map_alloc_error(err) }
	}
	return s.n_cons
}

// destroy releases all buffers owned by s idempotently.
pub fn (mut s ConstrainedSolution) destroy() {
	if s.has_bufs {
		s.x_buf.destroy()
		s.lambda_buf.destroy()
	}
	s = ConstrainedSolution{}
}

struct AugLagState {
	n_vars     int
	n_cons     int
	eval_fn    ConstrainedEvalFn = unsafe { nil }
	user_data  voidptr
	rels       []ConstraintRelation
	nan_policy kernels.NanPolicy
mut:
	lambda    []f64
	rho       f64
	grad_f    []f64
	c_vals    []f64
	c_jac     []f64
	evals     int
	cb_failed bool
}

@[inline]
fn aug_lag_active_term(li f64, rho f64, ci f64) f64 {
	// 2 * min_normal (2^-1021): halving an operand above this threshold is exact.
	two_min_norm := math.f64_from_bits(u64(0x0020000000000000))
	if math.abs(rho) >= two_min_norm {
		return ci * math.fma(0.5 * rho, ci, li)
	}
	if math.abs(ci) >= two_min_norm {
		return ci * math.fma(rho, 0.5 * ci, li)
	}
	return ci * (li + 0.5 * (rho * ci))
}

fn aug_lag_eval_fn(x []f64, mut grad []f64, user_data voidptr) !f64 {
	mut st := unsafe { &AugLagState(user_data) }
	n := st.n_vars
	m := st.n_cons
	f := st.eval_fn(x, mut st.grad_f, mut st.c_vals, mut st.c_jac, st.user_data) or {
		st.cb_failed = true
		return err
	}
	st.evals++
	if st.nan_policy == .reject {
		if !math.is_finite(f) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite objective')
		}
		validate_finite_slice(st.grad_f, .reject)!
		validate_finite_slice(st.c_vals, .reject)!
		validate_finite_slice(st.c_jac, .reject)!
	}
	for j := 0; j < n; j++ {
		grad[j] = st.grad_f[j]
	}
	mut aug := f
	rho := st.rho
	for i := 0; i < m; i++ {
		ci := st.c_vals[i]
		li := st.lambda[i]
		mut mult := 0.0
		if st.rels[i] == .eq {
			aug += aug_lag_active_term(li, rho, ci)
			mult = math.fma(rho, ci, li)
		} else {
			t := math.fma(rho, ci, li)
			if t > 0.0 {
				aug += aug_lag_active_term(li, rho, ci)
				mult = t
			} else {
				aug += -0.5 * (li / rho) * li
				mult = 0.0
			}
		}
		row_off := i * n
		for j := 0; j < n; j++ {
			grad[j] += mult * st.c_jac[row_off + j]
		}
	}
	if st.nan_policy == .reject {
		if !math.is_finite(aug) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite augmented objective')
		}
		validate_finite_slice(grad, .reject)!
	}
	return aug
}

fn kkt_proj_grad_norm(n int, x []f64, lowers []f64, uppers []f64, g []f64) f64 {
	mut max_v := 0.0
	for i := 0; i < n; i++ {
		li := lowers[i]
		ui := uppers[i]
		gi := g[i]
		if !math.is_finite(gi) {
			return math.nan()
		}
		mut viol := 0.0
		if li == ui {
			viol = 0.0
		} else if x[i] <= li {
			viol = if gi < 0.0 { -gi } else { 0.0 }
		} else if x[i] >= ui {
			viol = if gi > 0.0 { gi } else { 0.0 }
		} else {
			viol = math.abs(gi)
		}
		if viol > max_v {
			max_v = viol
		}
	}
	return max_v
}

// solve_constrained solves `problem` starting from `x0` via Augmented Lagrangian
// delegating box-constrained subproblems to `linalg.optimize`, checking `ctx`.
pub fn solve_constrained(ctx &bctx.Context, problem &ConstrainedProblem, x0 []f64, cfg ConstrainedConfig) !ConstrainedSolution {
	cfg.validate()!
	if !problem.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained problem')
	}
	n := problem.n_vars
	m := problem.n_cons
	if x0.len != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'x0 length mismatch')
	}
	validate_finite_slice(x0, cfg.nan_policy)!

	c_jac_len := checked_f64_workspace_len(m, n)!

	mut lowers := []f64{len: n, init: 0.0}
	mut uppers := []f64{len: n, init: 0.0}
	mut rels := []ConstraintRelation{len: m, init: .unset}
	mut x := []f64{len: n, init: 0.0}
	mut lambda := []f64{len: m, init: 0.0}
	mut grad_f := []f64{len: n, init: 0.0}
	mut grad_l := []f64{len: n, init: 0.0}
	mut c_vals := []f64{len: m, init: 0.0}
	mut c_jac := []f64{len: c_jac_len, init: 0.0}
	defer {
		unsafe {
			lowers.free()
			uppers.free()
			rels.free()
			x.free()
			lambda.free()
			grad_f.free()
			grad_l.free()
			c_vals.free()
			c_jac.free()
		}
	}
	for i := 0; i < n; i++ {
		lowers[i] = problem.lowers.at(i) or { return map_alloc_error(err) }
		uppers[i] = problem.uppers.at(i) or { return map_alloc_error(err) }
		if (!math.is_inf(lowers[i], -1) && x0[i] < lowers[i])
			|| (!math.is_inf(uppers[i], 1) && x0[i] > uppers[i]) {
			return errors.new_literal(err_invalid_problem, .invalid_input, 'initial point x0 violates box bounds')
		}
		x[i] = x0[i]
	}
	for i := 0; i < m; i++ {
		rels[i] = problem.relations.at(i) or { return map_alloc_error(err) }
	}
	ctx_st0 := check_ctx_status(ctx)!
	if ctx_st0 != .unset {
		return ConstrainedSolution{
			rep:         SolveReport{
				status: ctx_st0
			}
			n_vars:      n
			n_cons:      m
			initialized: true
		}
	}

	mut state := AugLagState{
		n_vars:     n
		n_cons:     m
		eval_fn:    problem.eval_fn
		user_data:  problem.user_data
		rels:       rels
		nan_policy: cfg.nan_policy
		lambda:     lambda
		rho:        cfg.initial_penalty
		grad_f:     grad_f
		c_vals:     c_vals
		c_jac:      c_jac
		evals:      0
	}
	mut box_obj := optimize.new_box_objective(lowers, uppers, aug_lag_eval_fn, &state) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_problem, .invalid_input, 'failed to construct box objective')
	}
	defer {
		box_obj.destroy()
	}

	inner_cfg := optimize.ContinuousConfig{
		method:          cfg.inner_method
		max_iterations:  cfg.inner_max_iters
		max_evals:       cfg.inner_max_evals
		grad_tol:        cfg.inner_grad_tol
		approx_grad_tol: math.max(cfg.inner_grad_tol, 1e-2)
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    if cfg.inner_method == .lbfgs { 10 } else { 0 }
	}

	mut last_viol := 0.0
	mut total_inner_iters := 0
	for outer := 1; outer <= cfg.max_outer_iters; outer++ {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return ConstrainedSolution{
				rep:         SolveReport{
					status:                   st
					iterations:               outer - 1
					evaluations:              state.evals
					max_constraint_violation: last_viol
				}
				n_vars:      n
				n_cons:      m
				initialized: true
			}
		}
		state.cb_failed = false
		mut inner_sol := optimize.minimize(ctx, &box_obj, x, inner_cfg) or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == optimize.err_callback_failed {
				return errors.new_literal(err_callback_failed, .unavailable, 'constrained eval callback failed')
			}
			if code == optimize.err_nan_or_inf {
				return ConstrainedSolution{
					rep:         SolveReport{
						status:                   .non_finite
						iterations:               outer
						evaluations:              state.evals
						max_constraint_violation: last_viol
					}
					n_vars:      n
					n_cons:      m
					initialized: true
				}
			}
			return errors.new_literal(err_invalid_problem, .invalid_input, 'inner optimization failed')
		}
		total_inner_iters += inner_sol.iterations()
		inner_st := inner_sol.status()
		if inner_st == .canceled || inner_st == .time_limit {
			inner_sol.destroy()
			return ConstrainedSolution{
				rep:         SolveReport{
					status:                   if inner_st == .canceled {
						SolveStatus.canceled
					} else {
						SolveStatus.deadline_exceeded
					}
					iterations:               outer
					evaluations:              state.evals
					max_constraint_violation: last_viol
				}
				n_vars:      n
				n_cons:      m
				initialized: true
			}
		}
		if inner_st == .numerical_failure {
			inner_sol.destroy()
			if state.cb_failed {
				return errors.new_literal(err_callback_failed, .unavailable, 'constrained eval callback failed')
			}
			return ConstrainedSolution{
				rep:         SolveReport{
					status:                   .non_finite
					iterations:               outer
					evaluations:              state.evals
					max_constraint_violation: last_viol
				}
				n_vars:      n
				n_cons:      m
				initialized: true
			}
		}
		if inner_sol.has_primal() {
			inner_sol.copy_values_into(mut x) or {
				errors.destroy_error(err)
				inner_sol.destroy()
				return errors.new_literal(err_invalid_problem, .invalid_input, 'failed to copy inner primal')
			}
		}
		inner_sol.destroy()

		f_cur := problem.eval_fn(x, mut grad_f, mut c_vals, mut c_jac, problem.user_data) or {
			errors.destroy_error(err)
			return errors.new_literal(err_callback_failed, .unavailable, 'constrained eval callback failed')
		}
		state.evals++
		mut outer_finite := math.is_finite(f_cur)
		if outer_finite {
			for v in grad_f {
				if !math.is_finite(v) {
					outer_finite = false
					break
				}
			}
		}
		if outer_finite {
			for v in c_vals {
				if !math.is_finite(v) {
					outer_finite = false
					break
				}
			}
		}
		if outer_finite {
			for v in c_jac {
				if !math.is_finite(v) {
					outer_finite = false
					break
				}
			}
		}
		if !outer_finite {
			return ConstrainedSolution{
				rep:         SolveReport{
					status:      .non_finite
					iterations:  outer
					evaluations: state.evals
				}
				n_vars:      n
				n_cons:      m
				initialized: true
			}
		}
		mut max_viol := 0.0
		for i := 0; i < m; i++ {
			ci := c_vals[i]
			if rels[i] == .eq {
				state.lambda[i] = math.fma(state.rho, ci, state.lambda[i])
				v := math.abs(ci)
				if v > max_viol {
					max_viol = v
				}
			} else {
				state.lambda[i] = math.max(0.0, math.fma(state.rho, ci, state.lambda[i]))
				v := math.max(0.0, ci)
				if v > max_viol {
					max_viol = v
				}
			}
			if !math.is_finite(state.lambda[i]) {
				return ConstrainedSolution{
					rep:         SolveReport{
						status:      .non_finite
						iterations:  outer
						evaluations: state.evals
					}
					n_vars:      n
					n_cons:      m
					initialized: true
				}
			}
		}
		last_viol = max_viol
		for j := 0; j < n; j++ {
			mut gl := grad_f[j]
			for i := 0; i < m; i++ {
				gl += state.lambda[i] * c_jac[i * n + j]
			}
			grad_l[j] = gl
		}
		kkt_norm := kkt_proj_grad_norm(n, x, lowers, uppers, grad_l)
		mut cs_ok := true
		for i := 0; i < m; i++ {
			if rels[i] == .le {
				cs := math.abs(state.lambda[i] * c_vals[i])
				if !math.is_finite(cs) {
					return ConstrainedSolution{
						rep:         SolveReport{
							status:      .non_finite
							iterations:  outer
							evaluations: state.evals
						}
						n_vars:      n
						n_cons:      m
						initialized: true
					}
				}
				if !cfg.constraint_tol.is_satisfied(cs, 1.0 + math.abs(state.lambda[i])) {
					cs_ok = false
				}
			}
		}
		if !math.is_finite(max_viol) || !math.is_finite(kkt_norm) {
			return ConstrainedSolution{
				rep:         SolveReport{
					status:      .non_finite
					iterations:  outer
					evaluations: state.evals
				}
				n_vars:      n
				n_cons:      m
				initialized: true
			}
		}
		kkt_tol := math.max(cfg.inner_grad_tol * 1000.0, cfg.constraint_tol.abs_tol)
		if cfg.constraint_tol.is_satisfied(max_viol, 1.0) && kkt_norm <= kkt_tol && cs_ok {
			mut x_buf := alloc_buf[f64](n)!
			mut ok := false
			defer {
				if !ok {
					x_buf.destroy()
				}
			}
			mut lambda_buf := alloc_buf[f64](m)!
			defer {
				if !ok {
					lambda_buf.destroy()
				}
			}
			for i := 0; i < n; i++ {
				x_buf.set(i, x[i]) or { return map_alloc_error(err) }
			}
			for i := 0; i < m; i++ {
				lambda_buf.set(i, state.lambda[i]) or { return map_alloc_error(err) }
			}
			ok = true
			return ConstrainedSolution{
				rep:         SolveReport{
					status:                   .converged
					iterations:               outer
					evaluations:              state.evals
					residual_l2:              kkt_norm
					max_constraint_violation: max_viol
				}
				n_vars:      n
				n_cons:      m
				obj_val:     f_cur
				x_buf:       x_buf
				lambda_buf:  lambda_buf
				has_bufs:    true
				initialized: true
			}
		}
		state.rho = math.min(cfg.max_penalty, state.rho * cfg.penalty_scale)
	}
	return ConstrainedSolution{
		rep:         SolveReport{
			status:                   .max_iterations
			iterations:               cfg.max_outer_iters
			evaluations:              state.evals
			max_constraint_violation: last_viol
		}
		n_vars:      n
		n_cons:      m
		initialized: true
	}
}
