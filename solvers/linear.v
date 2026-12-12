module solvers

import base.context as bctx
import base.errors
import kernels
import memory
import science.sparse

// LinearSolverMethod selects an iterative Krylov method over `science.sparse.Csr`.
// Zero value `.unset` fails closed.
pub enum LinearSolverMethod {
	unset
	cg
	bicgstab
	gmres
}

// InitialGuessMode declares whether iterative solvers start from zero or from
// the existing contents of `dst`. Zero value `.unset` fails closed.
pub enum InitialGuessMode {
	unset
	zero
	from_dst
}

// LinearSolveConfig defines method, iteration budget, restart dimension,
// stopping tolerance, and numeric/aliasing policies. Zero value fails closed.
pub struct LinearSolveConfig {
pub:
	method             LinearSolverMethod
	max_iters          int
	restart_dim        int
	tol                Tolerance
	fp_mode            kernels.FpMode
	nan_policy         kernels.NanPolicy
	alias_policy       memory.AliasPolicy
	initial_guess_mode InitialGuessMode
}

// validate verifies that all policies, tolerances, and budgets in c are valid.
pub fn (c LinearSolveConfig) validate() ! {
	if c.method == .unset || c.fp_mode == .unset || c.nan_policy == .unset
		|| c.alias_policy == .unset || c.initial_guess_mode == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in LinearSolveConfig')
	}
	if c.max_iters <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_iters must be positive')
	}
	if c.method == .gmres {
		if c.restart_dim <= 0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'gmres restart_dim must be positive')
		}
	} else if c.restart_dim != 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'restart_dim must be 0 for non-gmres methods')
	}
	c.tol.validate()!
}

// strict_cg_config returns a validated Conjugate Gradient preset starting from zero.
pub fn strict_cg_config(max_iters int, tol Tolerance) !LinearSolveConfig {
	cfg := LinearSolveConfig{
		method:             .cg
		max_iters:          max_iters
		restart_dim:        0
		tol:                tol
		fp_mode:            .strict
		nan_policy:         .reject
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	cfg.validate()!
	return cfg
}

// strict_bicgstab_config returns a validated BiCGSTAB preset starting from zero.
pub fn strict_bicgstab_config(max_iters int, tol Tolerance) !LinearSolveConfig {
	cfg := LinearSolveConfig{
		method:             .bicgstab
		max_iters:          max_iters
		restart_dim:        0
		tol:                tol
		fp_mode:            .strict
		nan_policy:         .reject
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	cfg.validate()!
	return cfg
}

// strict_gmres_config returns a validated restarted GMRES(m) preset starting from zero.
pub fn strict_gmres_config(max_iters int, restart_dim int, tol Tolerance) !LinearSolveConfig {
	cfg := LinearSolveConfig{
		method:             .gmres
		max_iters:          max_iters
		restart_dim:        restart_dim
		tol:                tol
		fp_mode:            .strict
		nan_policy:         .reject
		alias_policy:       .forbid_overlap
		initial_guess_mode: .zero
	}
	cfg.validate()!
	return cfg
}

// LinearSolver wraps a validated LinearSolveConfig for repeated sparse solves.
// Pure value struct (0 heap allocations). Zero value fails closed.
pub struct LinearSolver {
	cfg         LinearSolveConfig
	initialized bool
}

// new_linear_solver constructs a validated LinearSolver from cfg.
pub fn new_linear_solver(cfg LinearSolveConfig) !LinearSolver {
	cfg.validate()!
	return LinearSolver{
		cfg:         cfg
		initialized: true
	}
}

// is_valid reports whether s was constructed via new_linear_solver.
pub fn (s LinearSolver) is_valid() bool {
	return s.initialized && s.cfg.method != .unset
}

// config returns the configured LinearSolveConfig of s.
pub fn (s LinearSolver) config() LinearSolveConfig {
	return s.cfg
}

// solve_into solves `a * dst = b` without a preconditioner, checking `ctx` each iteration.
// Stages updates privately and commits `dst` ONLY when `status == .converged`; on any
// non-converged status (including `.max_iterations`, `.not_spd`, `.canceled`) or error,
// `dst` remains bit-for-bit unchanged. For `.cg`, `.not_spd` reports detected non-positive
// curvature `p^T A p <= 0` along explored Krylov directions (not full eigenvalue certification).
pub fn (s LinearSolver) solve_into(ctx &bctx.Context, a &sparse.Csr, b []f64, mut dst []f64) !SolveReport {
	_ = ctx
	_ = a
	_ = b
	_ = dst
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized linear solver')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// solve_preconditioned_into solves `a * dst = b` using `precond`, checking `ctx` each iteration.
// Stages updates privately and commits `dst` ONLY when `status == .converged`.
pub fn (s LinearSolver) solve_preconditioned_into(ctx &bctx.Context, a &sparse.Csr, precond &sparse.Preconditioner, b []f64, mut dst []f64) !SolveReport {
	_ = ctx
	_ = a
	_ = precond
	_ = b
	_ = dst
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized linear solver')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// solve_linear_into is a one-line convenience wrapper constructing a LinearSolver
// from cfg and solving `a * dst = b`.
pub fn solve_linear_into(ctx &bctx.Context, a &sparse.Csr, b []f64, mut dst []f64, cfg LinearSolveConfig) !SolveReport {
	solver := new_linear_solver(cfg)!
	return solver.solve_into(ctx, a, b, mut dst)
}
