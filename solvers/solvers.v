// Module solvers provides explicit-policy iterative sparse linear solvers
// (CG, BiCGSTAB, restarted GMRES), ODE integrators (RK4, adaptive Dormand-Prince
// RK45, implicit Backward Euler via `linalg.lu`), 1D Dirichlet Poisson BVP, and
// Augmented Lagrangian constrained nonlinear optimization built over `linalg.optimize`.
module solvers

import base.errors
import math

// Stable local error codes for module science.solvers (231000..231499).
pub const err_invalid_policy = 231001
pub const err_uninitialized = 231002
pub const err_invalid_problem = 231003
pub const err_invalid_tolerance = 231004
pub const err_shape_mismatch = 231005
pub const err_nan_or_inf = 231006
pub const err_overlap_denied = 231007
pub const err_nil_callback = 231008
pub const err_callback_failed = 231009
pub const err_no_solution = 231010
pub const err_limit_exceeded = 231011
pub const err_overflow = 231012
pub const err_allocation_failed = 231013
pub const err_singular_system = 231014

const err_stub_not_impl = 230499

// SolveStatus classifies solver termination explicitly so callers never conflate
// non-convergence, breakdown, underflow, or cancellation with `.converged`.
// Zero value `.unset` fails closed.
pub enum SolveStatus {
	unset
	converged
	max_iterations
	max_steps
	step_underflow
	stagnated
	breakdown
	singular
	not_spd
	canceled
	deadline_exceeded
	non_finite
}

// Tolerance specifies explicit absolute and relative stopping criteria
// `err <= abs_tol + rel_tol * scale`. Zero value `Tolerance{}` fails `validate()`.
pub struct Tolerance {
pub:
	abs_tol f64
	rel_tol f64
}

// validate verifies both tolerances are finite, non-negative, and not both zero.
pub fn (t Tolerance) validate() ! {
	if !math.is_finite(t.abs_tol) || !math.is_finite(t.rel_tol) {
		return errors.new_literal(err_invalid_tolerance, .invalid_input, 'tolerances must be finite')
	}
	if t.abs_tol < 0.0 || t.rel_tol < 0.0 || (t.abs_tol == 0.0 && t.rel_tol == 0.0) {
		return errors.new_literal(err_invalid_tolerance, .invalid_input, 'tolerances must be non-negative with at least one positive')
	}
}

// is_satisfied reports whether finite `err <= abs_tol + rel_tol * |scale|`.
pub fn (t Tolerance) is_satisfied(err f64, scale f64) bool {
	if !math.is_finite(err) || !math.is_finite(scale) || err < 0.0 {
		return false
	}
	if !math.is_finite(t.abs_tol) || !math.is_finite(t.rel_tol) || t.abs_tol < 0.0 || t.rel_tol < 0.0
		|| (t.abs_tol == 0.0 && t.rel_tol == 0.0) {
		return false
	}
	return err <= t.abs_tol + t.rel_tol * math.abs(scale)
}

// SolveReport summarizes termination status, iteration/step counters, and
// residual diagnostics for linear, ODE, BVP, and constrained solves.
pub struct SolveReport {
pub:
	status                   SolveStatus
	iterations               int
	evaluations              int
	accepted_steps           int
	rejected_steps           int
	residual_l2              f64
	rel_residual             f64
	max_constraint_violation f64
	final_time               f64
	final_step               f64
}

// has_solution reports whether `status` permits reading the computed solution (`.converged`).
pub fn (r SolveReport) has_solution() bool {
	return r.status == .converged
}
