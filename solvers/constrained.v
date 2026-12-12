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
	_ = lower
	_ = upper
	_ = relations
	_ = eval_fn
	_ = user_data
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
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
	_ = dst
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained solution')
	}
	if !s.rep.has_solution() || !s.has_bufs {
		return errors.new_literal(err_no_solution, .invalid_input, 'constrained solve did not converge')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// copy_multipliers_into copies the Lagrange multipliers into dst when `report().has_solution()`.
pub fn (s &ConstrainedSolution) copy_multipliers_into(mut dst []f64) !int {
	_ = dst
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized constrained solution')
	}
	if !s.rep.has_solution() || !s.has_bufs {
		return errors.new_literal(err_no_solution, .invalid_input, 'constrained solve did not converge')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases all buffers owned by s idempotently.
pub fn (mut s ConstrainedSolution) destroy() {
	if s.has_bufs {
		s.x_buf.destroy()
		s.lambda_buf.destroy()
	}
	s = ConstrainedSolution{}
}

// solve_constrained solves `problem` starting from `x0` via Augmented Lagrangian
// delegating box-constrained subproblems to `linalg.optimize`, checking `ctx`.
pub fn solve_constrained(ctx &bctx.Context, problem &ConstrainedProblem, x0 []f64, cfg ConstrainedConfig) !ConstrainedSolution {
	_ = ctx
	_ = problem
	_ = x0
	cfg.validate()!
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
