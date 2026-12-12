module solvers

import base.context as bctx
import base.errors
import kernels
import math
import memory

// TimeUnit explicitly declares the domain unit of an ODE independent variable `t`.
// Zero value `.unset` fails closed.
pub enum TimeUnit {
	unset
	dimensionless
	seconds
	milliseconds
}

// IntegratorMethod selects the ODE time-stepping scheme. Zero value `.unset` fails closed.
pub enum IntegratorMethod {
	unset
	rk4
	rk45_dormand_prince
	implicit_euler
}

// OdeRhsFn evaluates `dydt = f(t, y)` into `mut dydt` (length == y.len).
// `user_data` is caller-owned context passed last.
pub type OdeRhsFn = fn (t f64, y []f64, mut dydt []f64, user_data voidptr) !

// OdeProblem owns a validated initial-value problem `y'(t) = f(t, y)` on `[t0, t_end]`
// with explicit TimeUnit and owned initial condition `y0`.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct OdeProblem {
mut:
	t0          f64
	t_end       f64
	unit        TimeUnit
	n_dim       int
	y0_buf      memory.Buffer[f64]
	rhs         OdeRhsFn = unsafe { nil }
	user_data   voidptr
	initialized bool
}

// new_ode_problem constructs a validated forward-only OdeProblem (`t_end > t0`) by copying y0.
pub fn new_ode_problem(t0 f64, t_end f64, unit TimeUnit, y0 []f64, rhs OdeRhsFn, user_data voidptr) !OdeProblem {
	_ = t0
	_ = t_end
	_ = unit
	_ = y0
	_ = rhs
	_ = user_data
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether p holds a live initialized OdeProblem.
pub fn (p &OdeProblem) is_valid() bool {
	return p.initialized && p.n_dim > 0 && p.unit != .unset && p.rhs != unsafe { nil }
}

// dim returns the state vector dimension (0 if uninitialized).
pub fn (p &OdeProblem) dim() int {
	return if p.is_valid() { p.n_dim } else { 0 }
}

// t_start returns the initial time `t0` (0.0 if uninitialized).
pub fn (p &OdeProblem) t_start() f64 {
	return if p.is_valid() { p.t0 } else { 0.0 }
}

// t_final returns the target end time `t_end` (0.0 if uninitialized).
pub fn (p &OdeProblem) t_final() f64 {
	return if p.is_valid() { p.t_end } else { 0.0 }
}

// time_unit returns the explicit TimeUnit of p (`.unset` if uninitialized).
pub fn (p &OdeProblem) time_unit() TimeUnit {
	return if p.is_valid() { p.unit } else { .unset }
}

// destroy releases owned initial-state storage idempotently.
pub fn (mut p OdeProblem) destroy() {
	p.y0_buf.destroy()
	p = OdeProblem{}
}

// IntegratorConfig configures ODE integration method, step bounds, step budget,
// error tolerances, implicit Newton parameters, and trajectory recording.
// Zero value fails closed.
pub struct IntegratorConfig {
pub:
	method            IntegratorMethod
	initial_step      f64
	min_step          f64
	max_step          f64
	max_steps         int
	tol               Tolerance
	newton_max_iters  int
	newton_fd_step    f64
	record_trajectory bool
	max_saved_points  int
	nan_policy        kernels.NanPolicy
}

// validate verifies all step bounds, budgets, tolerances, and policies in c.
// Fixed-step `.rk4` requires zero Tolerance (`abs_tol == 0.0 && rel_tol == 0.0`).
// Fixed-step integrators permit one clipped final step `t_end - t <= initial_step`
// to land cleanly on `t_end`, reporting `.step_underflow` if `t + h == t`.
pub fn (c IntegratorConfig) validate() ! {
	if c.method == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset method or nan_policy in IntegratorConfig')
	}
	if !math.is_finite(c.initial_step) || !math.is_finite(c.min_step)
		|| !math.is_finite(c.max_step) || c.min_step <= 0.0 || c.initial_step <= 0.0
		|| c.max_step < c.min_step || c.initial_step < c.min_step || c.initial_step > c.max_step {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid step bounds in IntegratorConfig')
	}
	if c.max_steps <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_steps must be positive')
	}
	if c.method == .rk4 {
		if c.tol.abs_tol != 0.0 || c.tol.rel_tol != 0.0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'fixed-step rk4 requires zero unused Tolerance')
		}
	} else {
		c.tol.validate()!
	}
	if c.method == .implicit_euler {
		if c.newton_max_iters <= 0 || !math.is_finite(c.newton_fd_step) || c.newton_fd_step <= 0.0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid Newton parameters for implicit_euler')
		}
	} else if c.newton_max_iters != 0 || c.newton_fd_step != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'Newton parameters must be 0 for explicit integrators')
	}
	if c.record_trajectory && c.max_saved_points < 2 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_saved_points must be >= 2 when record_trajectory is true')
	}
	if !c.record_trajectory && c.max_saved_points != 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_saved_points must be 0 when record_trajectory is false')
	}
}

// strict_rk4_config returns a validated fixed-step RK4 preset (`tol = 0`, `nan_policy = .reject`).
pub fn strict_rk4_config(step f64, max_steps int) !IntegratorConfig {
	cfg := IntegratorConfig{
		method:            .rk4
		initial_step:      step
		min_step:          step
		max_step:          step
		max_steps:         max_steps
		tol:               Tolerance{}
		newton_max_iters:  0
		newton_fd_step:    0.0
		record_trajectory: false
		max_saved_points:  0
		nan_policy:        .reject
	}
	cfg.validate()!
	return cfg
}

// strict_rk45_config returns a validated adaptive Dormand-Prince RK45 preset (`nan_policy = .reject`).
pub fn strict_rk45_config(initial_step f64, min_step f64, max_step f64, max_steps int, tol Tolerance) !IntegratorConfig {
	cfg := IntegratorConfig{
		method:            .rk45_dormand_prince
		initial_step:      initial_step
		min_step:          min_step
		max_step:          max_step
		max_steps:         max_steps
		tol:               tol
		newton_max_iters:  0
		newton_fd_step:    0.0
		record_trajectory: false
		max_saved_points:  0
		nan_policy:        .reject
	}
	cfg.validate()!
	return cfg
}

// strict_implicit_euler_config returns a validated A-stable implicit Backward Euler preset
// (`newton_max_iters = 32`, `newton_fd_step = 1e-7`, `nan_policy = .reject`).
pub fn strict_implicit_euler_config(step f64, max_steps int, tol Tolerance) !IntegratorConfig {
	cfg := IntegratorConfig{
		method:            .implicit_euler
		initial_step:      step
		min_step:          step
		max_step:          step
		max_steps:         max_steps
		tol:               tol
		newton_max_iters:  32
		newton_fd_step:    1e-7
		record_trajectory: false
		max_saved_points:  0
		nan_policy:        .reject
	}
	cfg.validate()!
	return cfg
}

// OdeSolution owns the report, final state, and optional saved trajectory of an ODE solve.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct OdeSolution {
mut:
	rep         SolveReport
	n_dim       int
	final_buf   memory.Buffer[f64]
	has_final   bool
	n_points    int
	times_buf   memory.Buffer[f64]
	states_buf  memory.Buffer[f64]
	has_traj    bool
	initialized bool
}

// is_valid reports whether s holds a live OdeSolution.
pub fn (s &OdeSolution) is_valid() bool {
	return s.initialized && s.rep.status != .unset
}

// report returns the SolveReport for s.
pub fn (s &OdeSolution) report() SolveReport {
	return if s.is_valid() { s.rep } else { SolveReport{} }
}

// dim returns the state dimension (0 if uninitialized).
pub fn (s &OdeSolution) dim() int {
	return if s.is_valid() { s.n_dim } else { 0 }
}

// point_count returns the number of recorded trajectory points (0 if not recorded or uninitialized).
pub fn (s &OdeSolution) point_count() int {
	return if s.is_valid() && s.has_traj { s.n_points } else { 0 }
}

// copy_final_state_into copies the final state vector into dst when `report().has_solution()`.
pub fn (s &OdeSolution) copy_final_state_into(mut dst []f64) !int {
	_ = dst
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	if !s.rep.has_solution() || !s.has_final {
		return errors.new_literal(err_no_solution, .invalid_input, 'ode solve did not converge')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// time_at returns the i-th recorded trajectory timestamp.
pub fn (s &OdeSolution) time_at(index int) !f64 {
	_ = index
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// copy_state_at_into copies the i-th recorded trajectory state into dst (canonical `mut dst` first).
pub fn (s &OdeSolution) copy_state_at_into(mut dst []f64, index int) !int {
	_ = dst
	_ = index
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases all buffers owned by s idempotently.
pub fn (mut s OdeSolution) destroy() {
	if s.has_final {
		s.final_buf.destroy()
	}
	if s.has_traj {
		s.times_buf.destroy()
		s.states_buf.destroy()
	}
	s = OdeSolution{}
}

// Integrator wraps a validated IntegratorConfig for repeated ODE solves.
// Pure value struct (0 heap allocations). Zero value fails closed.
pub struct Integrator {
	cfg         IntegratorConfig
	initialized bool
}

// new_integrator constructs a validated Integrator from cfg.
pub fn new_integrator(cfg IntegratorConfig) !Integrator {
	cfg.validate()!
	return Integrator{
		cfg:         cfg
		initialized: true
	}
}

// is_valid reports whether ig was constructed via new_integrator.
pub fn (ig Integrator) is_valid() bool {
	return ig.initialized && ig.cfg.method != .unset
}

// solve integrates `problem` checking cooperative cancellation via `ctx`.
pub fn (ig Integrator) solve(ctx &bctx.Context, problem &OdeProblem) !OdeSolution {
	_ = ctx
	_ = problem
	if !ig.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized integrator')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
