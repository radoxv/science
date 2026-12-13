module solvers

import base.context as bctx
import base.errors
import kernels
import linalg
import math
import memory
import tensor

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
	if unit == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset time unit in OdeProblem')
	}
	if rhs == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'ode rhs callback cannot be nil')
	}
	if !math.is_finite(t0) || !math.is_finite(t_end) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'ode time bounds must be finite')
	}
	if t_end <= t0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'ode t_end must be > t0')
	}
	if y0.len == 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'ode initial state cannot be empty')
	}
	validate_finite_slice(y0, .reject)!
	mut y0_buf := alloc_buf[f64](y0.len)!
	mut ok := false
	defer {
		if !ok {
			y0_buf.destroy()
		}
	}
	for i := 0; i < y0.len; i++ {
		y0_buf.set(i, y0[i]) or { return map_alloc_error(err) }
	}
	ok = true
	return OdeProblem{
		t0:          t0
		t_end:       t_end
		unit:        unit
		n_dim:       y0.len
		y0_buf:      y0_buf
		rhs:         rhs
		user_data:   user_data
		initialized: true
	}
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
// When `record_trajectory` is true and accepted points exceed `max_saved_points`,
// the final slot (`max_saved_points - 1`) always retains the latest accepted `(t, y)`
// state (endpoint preserved, intermediate points past `max_saved_points - 1` overwritten).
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
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	if !s.rep.has_solution() || !s.has_final {
		return errors.new_literal(err_no_solution, .invalid_input, 'ode solve did not converge')
	}
	if dst.len != s.n_dim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'ode final state destination length mismatch')
	}
	for i := 0; i < s.n_dim; i++ {
		dst[i] = s.final_buf.at(i) or { return map_alloc_error(err) }
	}
	return s.n_dim
}

// time_at returns the i-th recorded trajectory timestamp.
pub fn (s &OdeSolution) time_at(index int) !f64 {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	if !s.has_traj {
		return errors.new_literal(err_no_solution, .invalid_input, 'no trajectory recorded')
	}
	if index < 0 || index >= s.n_points {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'trajectory index out of bounds')
	}
	return s.times_buf.at(index) or { return map_alloc_error(err) }
}

// copy_state_at_into copies the i-th recorded trajectory state into dst (canonical `mut dst` first).
pub fn (s &OdeSolution) copy_state_at_into(mut dst []f64, index int) !int {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode solution')
	}
	if !s.has_traj {
		return errors.new_literal(err_no_solution, .invalid_input, 'no trajectory recorded')
	}
	if index < 0 || index >= s.n_points {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'trajectory index out of bounds')
	}
	if dst.len != s.n_dim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'ode trajectory state destination length mismatch')
	}
	base := index * s.n_dim
	for i := 0; i < s.n_dim; i++ {
		dst[i] = s.states_buf.at(base + i) or { return map_alloc_error(err) }
	}
	return s.n_dim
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

struct OdeTrajAcc {
mut:
	enabled    bool
	max_points int
	n_dim      int
	n_points   int
	times      memory.Buffer[f64]
	states     memory.Buffer[f64]
}

fn new_ode_traj(enabled bool, max_points int, n_dim int) !OdeTrajAcc {
	if !enabled {
		return OdeTrajAcc{
			enabled: false
		}
	}
	total_cells := memory.checked_mul_u64(u64(max_points), u64(n_dim)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'ode trajectory buffer size overflow')
	}
	if total_cells > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'ode trajectory buffer size overflow')
	}
	mut times := alloc_buf[f64](max_points)!
	mut ok := false
	defer {
		if !ok {
			times.destroy()
		}
	}
	mut states := alloc_buf[f64](int(total_cells))!
	ok = true
	return OdeTrajAcc{
		enabled:    true
		max_points: max_points
		n_dim:      n_dim
		n_points:   0
		times:      times
		states:     states
	}
}

fn (mut tr OdeTrajAcc) destroy() {
	if tr.enabled {
		tr.times.destroy()
		tr.states.destroy()
	}
	tr = OdeTrajAcc{}
}

fn (mut tr OdeTrajAcc) record(t f64, y []f64) ! {
	if !tr.enabled {
		return
	}
	idx := if tr.n_points < tr.max_points {
		tr.n_points
	} else {
		tr.max_points - 1
	}
	tr.times.set(idx, t) or { return map_alloc_error(err) }
	base := idx * tr.n_dim
	for i := 0; i < tr.n_dim; i++ {
		tr.states.set(base + i, y[i]) or { return map_alloc_error(err) }
	}
	if tr.n_points < tr.max_points {
		tr.n_points++
	}
}

fn eval_ode_rhs_checked(problem &OdeProblem, t f64, y []f64, mut dydt []f64, nan_policy kernels.NanPolicy) !bool {
	problem.rhs(t, y, mut dydt, problem.user_data) or {
		errors.destroy_error(err)
		return errors.new_literal(err_callback_failed, .unavailable, 'ode rhs callback failed')
	}
	if nan_policy == .reject {
		for v in dydt {
			if !math.is_finite(v) {
				return false
			}
		}
	}
	return true
}

fn build_ode_solution(rep SolveReport, n_dim int, y []f64, mut traj OdeTrajAcc) !OdeSolution {
	if !rep.has_solution() {
		traj.destroy()
		return OdeSolution{
			rep:         rep
			n_dim:       n_dim
			has_final:   false
			has_traj:    false
			initialized: true
		}
	}
	mut final_buf := alloc_buf[f64](n_dim)!
	mut ok := false
	defer {
		if !ok {
			final_buf.destroy()
			traj.destroy()
		}
	}
	for i := 0; i < n_dim; i++ {
		final_buf.set(i, y[i]) or { return map_alloc_error(err) }
	}
	ok = true
	has_traj := traj.enabled
	n_points := traj.n_points
	times_buf := traj.times
	states_buf := traj.states
	traj.enabled = false
	return OdeSolution{
		rep:         rep
		n_dim:       n_dim
		final_buf:   final_buf
		has_final:   true
		n_points:    n_points
		times_buf:   times_buf
		states_buf:  states_buf
		has_traj:    has_traj
		initialized: true
	}
}

fn solve_ode_rk4(ig Integrator, ctx &bctx.Context, problem &OdeProblem, mut y []f64, mut traj OdeTrajAcc) !OdeSolution {
	n := problem.n_dim
	mut k1 := []f64{len: n, init: 0.0}
	mut k2 := []f64{len: n, init: 0.0}
	mut k3 := []f64{len: n, init: 0.0}
	mut k4 := []f64{len: n, init: 0.0}
	mut y_tmp := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			k1.free()
			k2.free()
			k3.free()
			k4.free()
			y_tmp.free()
		}
	}
	mut t := problem.t0
	mut accepted := 0
	mut evals := 0
	mut last_h := ig.cfg.initial_step
	for t < problem.t_end {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return build_ode_solution(SolveReport{
				status:         st
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		if accepted >= ig.cfg.max_steps {
			return build_ode_solution(SolveReport{
				status:         .max_steps
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		rem := problem.t_end - t
		is_final := rem <= ig.cfg.initial_step
		h := if is_final { rem } else { ig.cfg.initial_step }
		if t + h == t {
			return build_ode_solution(SolveReport{
				status:         .step_underflow
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		if !eval_ode_rhs_checked(problem, t, y, mut k1, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals + 1
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		evals++
		half_h := 0.5 * h
		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + half_h * k1[i]
		}
		if !eval_ode_rhs_checked(problem, t + half_h, y_tmp, mut k2, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals + 1
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		evals++
		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + half_h * k2[i]
		}
		if !eval_ode_rhs_checked(problem, t + half_h, y_tmp, mut k3, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals + 1
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		evals++
		t_next := if is_final { problem.t_end } else { t + h }
		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h * k3[i]
		}
		if !eval_ode_rhs_checked(problem, t_next, y_tmp, mut k4, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals + 1
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		evals++
		h6 := h / 6.0
		for i := 0; i < n; i++ {
			yi := y[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
			if ig.cfg.nan_policy == .reject && !math.is_finite(yi) {
				return build_ode_solution(SolveReport{
					status:         .non_finite
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			y_tmp[i] = yi
		}
		for i := 0; i < n; i++ {
			y[i] = y_tmp[i]
		}
		t = t_next
		accepted++
		last_h = h
		traj.record(t, y)!
	}
	return build_ode_solution(SolveReport{
		status:         .converged
		accepted_steps: accepted
		evaluations:    evals
		final_time:     t
		final_step:     last_h
	}, n, y, mut traj)
}

fn solve_ode_rk45(ig Integrator, ctx &bctx.Context, problem &OdeProblem, mut y []f64, mut traj OdeTrajAcc) !OdeSolution {
	n := problem.n_dim
	mut k1 := []f64{len: n, init: 0.0}
	mut k2 := []f64{len: n, init: 0.0}
	mut k3 := []f64{len: n, init: 0.0}
	mut k4 := []f64{len: n, init: 0.0}
	mut k5 := []f64{len: n, init: 0.0}
	mut k6 := []f64{len: n, init: 0.0}
	mut k7 := []f64{len: n, init: 0.0}
	mut y_new := []f64{len: n, init: 0.0}
	mut y_tmp := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			k1.free()
			k2.free()
			k3.free()
			k4.free()
			k5.free()
			k6.free()
			k7.free()
			y_new.free()
			y_tmp.free()
		}
	}

	mut t := problem.t0
	mut h := ig.cfg.initial_step
	mut accepted := 0
	mut rejected := 0
	mut evals := 0
	mut last_h := h

	if !eval_ode_rhs_checked(problem, t, y, mut k1, ig.cfg.nan_policy)! {
		return build_ode_solution(SolveReport{
			status:      .non_finite
			evaluations: 1
			final_time:  t
			final_step:  h
		}, n, y, mut traj)
	}
	evals++

	for t < problem.t_end {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return build_ode_solution(SolveReport{
				status:         st
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		if accepted + rejected >= ig.cfg.max_steps {
			return build_ode_solution(SolveReport{
				status:         .max_steps
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		rem := problem.t_end - t
		mut is_final := false
		mut h_step := h
		if h_step >= rem {
			h_step = rem
			is_final = true
		}
		if t + h_step == t {
			return build_ode_solution(SolveReport{
				status:         .step_underflow
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}

		// Dormand-Prince 5(4) stages
		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h_step * (0.2 * k1[i])
		}
		if !eval_ode_rhs_checked(problem, t + 0.2 * h_step, y_tmp, mut k2, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h_step * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i])
		}
		if !eval_ode_rhs_checked(problem, t + 0.3 * h_step, y_tmp, mut k3, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h_step * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] +
				(32.0 / 9.0) * k3[i])
		}
		if !eval_ode_rhs_checked(problem, t + 0.8 * h_step, y_tmp, mut k4, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h_step * ((19372.0 / 6561.0) * k1[i] - (25360.0 / 2187.0) * k2[i] +
				(64448.0 / 6561.0) * k3[i] - (212.0 / 729.0) * k4[i])
		}
		if !eval_ode_rhs_checked(problem, t + (8.0 / 9.0) * h_step, y_tmp, mut k5, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		t_next := if is_final { problem.t_end } else { t + h_step }
		for i := 0; i < n; i++ {
			y_tmp[i] = y[i] + h_step * ((9017.0 / 3168.0) * k1[i] - (355.0 / 33.0) * k2[i] +
				(46732.0 / 5247.0) * k3[i] + (49.0 / 176.0) * k4[i] - (5103.0 / 18656.0) * k5[i])
		}
		if !eval_ode_rhs_checked(problem, t_next, y_tmp, mut k6, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		mut finite_ok := true
		for i := 0; i < n; i++ {
			yi := y[i] + h_step * ((35.0 / 384.0) * k1[i] + (500.0 / 1113.0) * k3[i] +
				(125.0 / 192.0) * k4[i] - (2187.0 / 6784.0) * k5[i] + (11.0 / 84.0) * k6[i])
			if ig.cfg.nan_policy == .reject && !math.is_finite(yi) {
				finite_ok = false
				break
			}
			y_new[i] = yi
		}
		if !finite_ok {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}

		if !eval_ode_rhs_checked(problem, t_next, y_new, mut k7, ig.cfg.nan_policy)! {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals + 1
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}
		evals++

		mut err_sq := 0.0
		mut force_reject := false
		for i := 0; i < n; i++ {
			ei := math.abs(h_step * ((71.0 / 57600.0) * k1[i] - (71.0 / 16695.0) * k3[i] +
				(71.0 / 1920.0) * k4[i] - (17253.0 / 339200.0) * k5[i] +
				(22.0 / 525.0) * k6[i] - (1.0 / 40.0) * k7[i]))
			scale := ig.cfg.tol.abs_tol +
				ig.cfg.tol.rel_tol * math.max(math.abs(y[i]), math.abs(y_new[i]))
			if !math.is_finite(ei) || !math.is_finite(scale) {
				return build_ode_solution(SolveReport{
					status:         .non_finite
					accepted_steps: accepted
					rejected_steps: rejected
					evaluations:    evals
					final_time:     t
					final_step:     h_step
				}, n, y, mut traj)
			}
			if ei == 0.0 {
				continue
			}
			if scale == 0.0 {
				force_reject = true
				break
			}
			ratio := ei / scale
			if !math.is_finite(ratio) {
				force_reject = true
				break
			}
			err_sq += ratio * ratio
		}
		err_norm := if force_reject { 2.0 } else { math.sqrt(err_sq / f64(n)) }
		if !math.is_finite(err_norm) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
		}

		if err_norm <= 1.0 {
			for i := 0; i < n; i++ {
				y[i] = y_new[i]
				k1[i] = k7[i]
			}
			t = t_next
			accepted++
			last_h = h_step
			traj.record(t, y)!
			if !is_final {
				factor := if err_norm == 0.0 {
					5.0
				} else {
					math.min(5.0, math.max(0.2, 0.9 * math.pow(err_norm, -0.2)))
				}
				h = math.min(ig.cfg.max_step, math.max(ig.cfg.min_step, h_step * factor))
			}
		} else {
			rejected++
			if h_step <= ig.cfg.min_step || is_final {
				if h_step <= ig.cfg.min_step {
					return build_ode_solution(SolveReport{
						status:         .step_underflow
						accepted_steps: accepted
						rejected_steps: rejected
						evaluations:    evals
						final_time:     t
						final_step:     h_step
					}, n, y, mut traj)
				}
			}
			factor := math.max(0.2, 0.9 * math.pow(err_norm, -0.2))
			next_h := math.max(ig.cfg.min_step, h_step * factor)
			if next_h >= h_step && h_step <= ig.cfg.min_step {
				return build_ode_solution(SolveReport{
					status:         .step_underflow
					accepted_steps: accepted
					rejected_steps: rejected
					evaluations:    evals
					final_time:     t
					final_step:     h_step
				}, n, y, mut traj)
			}
			h = next_h
		}
	}
	return build_ode_solution(SolveReport{
		status:         .converged
		accepted_steps: accepted
		rejected_steps: rejected
		evaluations:    evals
		final_time:     t
		final_step:     last_h
	}, n, y, mut traj)
}

fn newton_linear_solve(n int, j_data []f64, rhs []f64, mut delta []f64) !SolveStatus {
	j_dims := [n, n]
	v_dims := [n]
	defer {
		unsafe {
			j_dims.free()
			v_dims.free()
		}
	}
	j_shape := tensor.new_shape(j_dims) or {
		errors.destroy_error(err)
		return .non_finite
	}
	v_shape := tensor.new_shape(v_dims) or {
		errors.destroy_error(err)
		return .non_finite
	}
	mut j_ten := tensor.from_slice[f64](j_data, j_shape, .row_major) or {
		errors.destroy_error(err)
		return .non_finite
	}
	defer {
		j_ten.destroy()
	}
	mut b_ten := tensor.from_slice[f64](rhs, v_shape, .row_major) or {
		errors.destroy_error(err)
		return .non_finite
	}
	defer {
		b_ten.destroy()
	}
	mut d_ten := tensor.zeros[f64](v_shape, .row_major) or {
		errors.destroy_error(err)
		return .non_finite
	}
	defer {
		d_ten.destroy()
	}
	j_view := j_ten.as_view() or {
		errors.destroy_error(err)
		return .non_finite
	}
	b_view := b_ten.as_view() or {
		errors.destroy_error(err)
		return .non_finite
	}
	mut d_mv := d_ten.as_mut_view() or {
		errors.destroy_error(err)
		return .non_finite
	}
	mut lu_f := linalg.lu(j_view, linalg.strict_factor_config()) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == linalg.err_singular_matrix {
			return .singular
		}
		return .non_finite
	}
	defer {
		lu_f.destroy()
	}
	lu_f.solve_into(b_view, mut d_mv) or {
		errors.destroy_error(err)
		return .non_finite
	}
	d_view := d_ten.as_view() or {
		errors.destroy_error(err)
		return .non_finite
	}
	for i := 0; i < n; i++ {
		delta[i] = d_view.at_1d(i64(i)) or {
			errors.destroy_error(err)
			return .non_finite
		}
	}
	return .unset
}

fn solve_ode_implicit_euler(ig Integrator, ctx &bctx.Context, problem &OdeProblem, mut y []f64, mut traj OdeTrajAcc) !OdeSolution {
	n := problem.n_dim
	j_len_u64 := memory.checked_mul_u64(u64(n), u64(n)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'implicit euler jacobian size overflow')
	}
	if j_len_u64 > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'implicit euler jacobian size overflow')
	}
	mut y_next := []f64{len: n, init: 0.0}
	mut f_next := []f64{len: n, init: 0.0}
	mut f_pert := []f64{len: n, init: 0.0}
	mut g_vec := []f64{len: n, init: 0.0}
	mut y_pert := []f64{len: n, init: 0.0}
	mut delta := []f64{len: n, init: 0.0}
	mut j_data := []f64{len: int(j_len_u64), init: 0.0}
	defer {
		unsafe {
			y_next.free()
			f_next.free()
			f_pert.free()
			g_vec.free()
			y_pert.free()
			delta.free()
			j_data.free()
		}
	}
	mut t := problem.t0
	mut accepted := 0
	mut evals := 0
	mut last_h := ig.cfg.initial_step

	for t < problem.t_end {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return build_ode_solution(SolveReport{
				status:         st
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		if accepted >= ig.cfg.max_steps {
			return build_ode_solution(SolveReport{
				status:         .max_steps
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     last_h
			}, n, y, mut traj)
		}
		rem := problem.t_end - t
		is_final := rem <= ig.cfg.initial_step
		h := if is_final { rem } else { ig.cfg.initial_step }
		if t + h == t {
			return build_ode_solution(SolveReport{
				status:         .step_underflow
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		t_next := if is_final { problem.t_end } else { t + h }
		for i := 0; i < n; i++ {
			y_next[i] = y[i]
		}
		mut converged := false
		for _ in 0 .. ig.cfg.newton_max_iters {
			if !eval_ode_rhs_checked(problem, t_next, y_next, mut f_next, ig.cfg.nan_policy)! {
				return build_ode_solution(SolveReport{
					status:         .non_finite
					accepted_steps: accepted
					evaluations:    evals + 1
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			evals++
			mut g_norm := 0.0
			mut y_norm := 0.0
			for i := 0; i < n; i++ {
				gi := y_next[i] - y[i] - h * f_next[i]
				g_vec[i] = -gi
				g_norm = math.max(g_norm, math.abs(gi))
				y_norm = math.max(y_norm, math.abs(y_next[i]))
			}
			if ig.cfg.tol.is_satisfied(g_norm, 1.0 + y_norm) {
				converged = true
				break
			}
			for j := 0; j < n; j++ {
				for i := 0; i < n; i++ {
					y_pert[i] = y_next[i]
				}
				eps := ig.cfg.newton_fd_step * math.max(1.0, math.abs(y_next[j]))
				y_pert[j] += eps
				if !eval_ode_rhs_checked(problem, t_next, y_pert, mut f_pert, ig.cfg.nan_policy)! {
					return build_ode_solution(SolveReport{
						status:         .non_finite
						accepted_steps: accepted
						evaluations:    evals + 1
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
				evals++
				for i := 0; i < n; i++ {
					df_ij := (f_pert[i] - f_next[i]) / eps
					j_data[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - h * df_ij
				}
			}
			lin_st := newton_linear_solve(n, j_data, g_vec, mut delta)!
			if lin_st != .unset {
				return build_ode_solution(SolveReport{
					status:         lin_st
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			mut d_norm := 0.0
			for i := 0; i < n; i++ {
				y_next[i] += delta[i]
				if ig.cfg.nan_policy == .reject && !math.is_finite(y_next[i]) {
					return build_ode_solution(SolveReport{
						status:         .non_finite
						accepted_steps: accepted
						evaluations:    evals
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
				d_norm = math.max(d_norm, math.abs(delta[i]))
			}
			if ig.cfg.tol.is_satisfied(d_norm, y_norm) {
				converged = true
				break
			}
		}
		if !converged {
			return build_ode_solution(SolveReport{
				status:         .breakdown
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
		}
		for i := 0; i < n; i++ {
			y[i] = y_next[i]
		}
		t = t_next
		accepted++
		last_h = h
		traj.record(t, y)!
	}
	return build_ode_solution(SolveReport{
		status:         .converged
		accepted_steps: accepted
		evaluations:    evals
		final_time:     t
		final_step:     last_h
	}, n, y, mut traj)
}

// solve integrates `problem` checking cooperative cancellation via `ctx`.
pub fn (ig Integrator) solve(ctx &bctx.Context, problem &OdeProblem) !OdeSolution {
	if !ig.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized integrator')
	}
	if !problem.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ode problem')
	}
	n := problem.n_dim
	mut y := []f64{len: n, init: 0.0}
	defer {
		unsafe { y.free() }
	}
	for i := 0; i < n; i++ {
		y[i] = problem.y0_buf.at(i) or { return map_alloc_error(err) }
	}
	ctx_st0 := check_ctx_status(ctx)!
	if ctx_st0 != .unset {
		return OdeSolution{
			rep:         SolveReport{
				status:     ctx_st0
				final_time: problem.t0
			}
			n_dim:       n
			has_final:   false
			has_traj:    false
			initialized: true
		}
	}
	mut traj := new_ode_traj(ig.cfg.record_trajectory, ig.cfg.max_saved_points, n)!
	mut ok := false
	defer {
		if !ok {
			traj.destroy()
		}
	}
	traj.record(problem.t0, y)!
	sol := match ig.cfg.method {
		.rk4 {
			solve_ode_rk4(ig, ctx, problem, mut y, mut traj)!
		}
		.rk45_dormand_prince {
			solve_ode_rk45(ig, ctx, problem, mut y, mut traj)!
		}
		.implicit_euler {
			solve_ode_implicit_euler(ig, ctx, problem, mut y, mut traj)!
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset integrator method')
		}
	}
	ok = true
	return sol
}
