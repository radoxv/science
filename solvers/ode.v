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

fn slice_all_finite(vals []f64) bool {
	for v in vals {
		if !math.is_finite(v) {
			return false
		}
	}
	return true
}

const f64_min_normal = math.f64_from_bits(u64(0x0010000000000000))
const rk4_split_thresh = math.ldexp(1.0, 500)
const rk4_split_hi = math.ldexp(1.0, -12)

fn rk4_exp_grow_compress(mut e []f64, len int, b f64) int {
	mut q := b
	mut k := 0
	for i := 0; i < len; i++ {
		a := e[i]
		s := q + a
		v := s - q
		err := (q - (s - v)) + (a - v)
		if err != 0.0 {
			e[k] = err
			k++
		}
		q = s
	}
	if q != 0.0 {
		e[k] = q
		k++
	}
	if k <= 1 {
		return k
	}
	mut q_top := e[k - 1]
	mut bottom := k - 1
	for i := k - 2; i >= 0; i-- {
		a := e[i]
		s := q_top + a
		v := s - q_top
		h := (q_top - (s - v)) + (a - v)
		if h != 0.0 {
			e[bottom] = s
			bottom--
			q_top = h
		} else {
			q_top = s
		}
	}
	e[bottom] = q_top
	mut top := 0
	mut q_bot := e[bottom]
	for i := bottom + 1; i < k; i++ {
		a := e[i]
		s := a + q_bot
		v := s - a
		h := (a - (s - v)) + (q_bot - v)
		if h != 0.0 {
			e[top] = h
			top++
		}
		q_bot = s
	}
	if q_bot != 0.0 {
		e[top] = q_bot
		top++
	}
	return top
}

@[inline]
fn rk4_half_inc(h f64, k f64) f64 {
	half_h := 0.5 * h
	if math.abs(half_h) >= f64_min_normal {
		p := half_h * k
		if math.abs(p) >= f64_min_normal || k == 0.0 {
			return p
		}
	}
	if h == 0.0 || k == 0.0 {
		return 0.0
	}
	mh, eh := math.frexp(h)
	mk, ek := math.frexp(k)
	return math.ldexp(0.5 * mh * mk, eh + ek)
}

// rk4_exp_overflow_below_midpoint decides whether exact |mh * S| < ldexp(3*(2^1025 - 2^971), -eh),
// i.e., whether |(h / 6) * S| lies strictly below the binary64 overflow threshold 2^1024 - 2^970
// (in which case IEEE-754 round-to-nearest-even returns ±max_f64 rather than ±Inf).
fn rk4_exp_overflow_below_midpoint(mh f64, eh int, hi_e []f64, hi_len int, lo_e []f64, lo_len int) bool {
	if eh < -4 || eh > 1024 {
		return false
	}
	abs_mh := math.abs(mh)
	// Determine exact sign of S from the normalized top limb so we work with |S| > 0.
	s_neg := if hi_len > 0 {
		hi_e[hi_len - 1] < 0.0
	} else if lo_len > 0 {
		lo_e[lo_len - 1] < 0.0
	} else {
		return true
	}
	// Build exact two-tier expansion of |mh * S| - B where B = ldexp(3*(2^1025 - 2^971), -eh),
	// represented in hi units (2^512) as b1 = ldexp(1.5, 514 - eh) and b2 = -ldexp(1.5, 460 - eh).
	mut p_hi := []f64{len: 32, init: 0.0}
	mut p_lo := []f64{len: 48, init: 0.0}
	defer {
		unsafe {
			p_hi.free()
			p_lo.free()
		}
	}
	mut ph_len := 0
	mut pl_len := 0
	mut tail_sign := 0
	for i := 0; i < hi_len; i++ {
		x := if s_neg { -hi_e[i] } else { hi_e[i] }
		pr := abs_mh * x
		pe := math.fma(abs_mh, x, -pr)
		if pr != 0.0 {
			ph_len = rk4_exp_grow_compress(mut p_hi, ph_len, pr)
		}
		if pe != 0.0 {
			ph_len = rk4_exp_grow_compress(mut p_hi, ph_len, pe)
		}
	}
	for i := 0; i < lo_len; i++ {
		x := if s_neg { -lo_e[i] } else { lo_e[i] }
		if x == 0.0 {
			continue
		}
		if math.abs(x) >= math.ldexp(1.0, -969) {
			pr := abs_mh * x
			pe := math.fma(abs_mh, x, -pr)
			if pr != 0.0 {
				pl_len = rk4_exp_grow_compress(mut p_lo, pl_len, pr)
			}
			if pe != 0.0 {
				pl_len = rk4_exp_grow_compress(mut p_lo, pl_len, pe)
			}
		} else {
			// Tiny subnormal tail (< 2^-969): record leading sign (lo_e is ascending in magnitude).
			tail_sign = if x < 0.0 { -1 } else { 1 }
		}
	}
	b1_exp := 514 - eh
	b2_exp := 460 - eh
	b1 := math.ldexp(1.5, b1_exp)
	b2 := math.ldexp(1.5, b2_exp)
	if !math.is_finite(b1) || !math.is_finite(b2) {
		return false
	}
	// Subtract B = b1 - b2 (in hi units = 2^512): add -b1 and +b2.
	if b1_exp >= -12 {
		ph_len = rk4_exp_grow_compress(mut p_hi, ph_len, -b1)
	} else {
		pl_len = rk4_exp_grow_compress(mut p_lo, pl_len, -math.ldexp(1.5, b1_exp + 512))
	}
	if b2_exp >= -12 {
		ph_len = rk4_exp_grow_compress(mut p_hi, ph_len, b2)
	} else {
		pl_len = rk4_exp_grow_compress(mut p_lo, pl_len, math.ldexp(1.5, b2_exp + 512))
	}
	// Normalize carry/borrow across 2^500 so the top non-zero limb determines exact sign.
	for _ in 0 .. 4 {
		mut moved := false
		mut new_l := 0
		for i := 0; i < pl_len; i++ {
			if math.abs(p_lo[i]) >= rk4_split_thresh {
				ph_len = rk4_exp_grow_compress(mut p_hi, ph_len, math.ldexp(p_lo[i], -512))
				moved = true
			} else {
				p_lo[new_l] = p_lo[i]
				new_l++
			}
		}
		pl_len = new_l
		mut new_h := 0
		for i := 0; i < ph_len; i++ {
			if math.abs(p_hi[i]) < rk4_split_hi {
				pl_len = rk4_exp_grow_compress(mut p_lo, pl_len, math.ldexp(p_hi[i], 512))
				moved = true
			} else {
				p_hi[new_h] = p_hi[i]
				new_h++
			}
		}
		ph_len = new_h
		if !moved {
			break
		}
	}
	if ph_len > 0 {
		return p_hi[ph_len - 1] < 0.0
	}
	if pl_len > 0 {
		return p_lo[pl_len - 1] < 0.0
	}
	return tail_sign < 0
}

fn rk4_step_inc(h f64, k1 f64, k2 f64, k3 f64, k4 f64) f64 {
	if h == 0.0 {
		return 0.0
	}
	if !math.is_finite(h) || !math.is_finite(k1) || !math.is_finite(k2) || !math.is_finite(k3)
		|| !math.is_finite(k4) {
		return (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
	}
	if k1 == k2 && k2 == k3 && k3 == k4 {
		return h * k1
	}
	h6 := h / 6.0
	k_sum := k1 + 2.0 * k2 + 2.0 * k3 + k4
	if math.abs(h6) >= f64_min_normal && math.is_finite(k_sum) {
		p := h6 * k_sum
		if math.is_finite(p) && math.abs(p) < math.ldexp(1.0, 1022)
			&& (math.abs(p) >= f64_min_normal || k_sum == 0.0) {
			return p
		}
	}
	// Exact two-tier Shewchuk expansion of (k1 + k2 + k2 + k3 + k3 + k4) with
	// bidirectional carry/borrow across 2^500 so cross-tier cancellation preserves small terms.
	terms := [k1, k2, k2, k3, k3, k4]!
	mut hi_e := []f64{len: 24, init: 0.0}
	mut lo_e := []f64{len: 36, init: 0.0}
	defer {
		unsafe {
			hi_e.free()
			lo_e.free()
		}
	}
	mut hi_len := 0
	mut lo_len := 0
	for term in terms {
		if term == 0.0 {
			continue
		}
		if math.abs(term) >= rk4_split_thresh {
			hi_len = rk4_exp_grow_compress(mut hi_e, hi_len, math.ldexp(term, -512))
		} else {
			lo_len = rk4_exp_grow_compress(mut lo_e, lo_len, term)
		}
	}
	// Normalize carry (lo >= 2^500 -> hi) and borrow (hi < 2^-12 -> lo) before collapsing.
	for _ in 0 .. 4 {
		mut moved := false
		mut new_lo := 0
		for i := 0; i < lo_len; i++ {
			if math.abs(lo_e[i]) >= rk4_split_thresh {
				hi_len = rk4_exp_grow_compress(mut hi_e, hi_len, math.ldexp(lo_e[i], -512))
				moved = true
			} else {
				lo_e[new_lo] = lo_e[i]
				new_lo++
			}
		}
		lo_len = new_lo
		mut new_hi := 0
		for i := 0; i < hi_len; i++ {
			if math.abs(hi_e[i]) < rk4_split_hi {
				lo_len = rk4_exp_grow_compress(mut lo_e, lo_len, math.ldexp(hi_e[i], 512))
				moved = true
			} else {
				hi_e[new_hi] = hi_e[i]
				new_hi++
			}
		}
		hi_len = new_hi
		if !moved {
			break
		}
	}
	// Fold hi into lo when hi is a single limb near the 2^500 split boundary (<= 2^502)
	// so cross-tier cancellation (e.g., +2^500 with -(2^500 - 2^447) - 2^445) preserves residual limbs.
	if hi_len == 1 && math.abs(hi_e[0]) <= math.ldexp(1.0, -10) && lo_len > 0 {
		lo_len = rk4_exp_grow_compress(mut lo_e, lo_len, math.ldexp(hi_e[0], 512))
		hi_len = 0
	}
	mut lo_sum := 0.0
	for i := 0; i < lo_len; i++ {
		lo_sum += lo_e[i]
	}
	mh, eh := math.frexp(h)
	if hi_len > 0 {
		s_hi := hi_e[hi_len - 1]
		mut hi_rest := 0.0
		for i := 0; i < hi_len - 1; i++ {
			hi_rest += hi_e[i]
		}
		m_hi, ehi := math.frexp(s_hi)
		scaled_lo := if lo_sum != 0.0 { math.ldexp(lo_sum, -(ehi + 512)) } else { 0.0 }
		m_lo := math.ldexp(hi_rest, -ehi) + scaled_lo
		p_hi := mh * m_hi
		p_lo := math.fma(mh, m_hi, -p_hi) + mh * m_lo
		q_hi := p_hi / 6.0
		r_hi := math.fma(-6.0, q_hi, p_hi)
		q_lo := (r_hi + p_lo) / 6.0
		res := math.ldexp(q_hi + q_lo, eh + ehi + 512)
		if !math.is_finite(res) && rk4_exp_overflow_below_midpoint(mh, eh, hi_e, hi_len, lo_e, lo_len) {
			return if res < 0.0 { -math.max_f64 } else { math.max_f64 }
		}
		if math.abs(res) == math.max_f64
			&& !rk4_exp_overflow_below_midpoint(mh, eh, hi_e, hi_len, lo_e, lo_len) {
			return if res < 0.0 { math.inf(-1) } else { math.inf(1) }
		}
		return res
	}
	if lo_len == 0 {
		return 0.0
	}
	s_hi := lo_e[lo_len - 1]
	mut lo_rest := 0.0
	for i := 0; i < lo_len - 1; i++ {
		lo_rest += lo_e[i]
	}
	m_hi, elo := math.frexp(s_hi)
	m_lo := math.ldexp(lo_rest, -elo)
	p_hi := mh * m_hi
	p_lo := math.fma(mh, m_hi, -p_hi) + mh * m_lo
	q_hi := p_hi / 6.0
	r_hi := math.fma(-6.0, q_hi, p_hi)
	q_lo := (r_hi + p_lo) / 6.0
	res := math.ldexp(q_hi + q_lo, eh + elo)
	if !math.is_finite(res) && rk4_exp_overflow_below_midpoint(mh, eh, hi_e, hi_len, lo_e, lo_len) {
		return if res < 0.0 { -math.max_f64 } else { math.max_f64 }
	}
	if math.abs(res) == math.max_f64
		&& !rk4_exp_overflow_below_midpoint(mh, eh, hi_e, hi_len, lo_e, lo_len) {
		return if res < 0.0 { math.inf(-1) } else { math.inf(1) }
	}
	return res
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
			y_tmp[i] = y[i] + rk4_half_inc(h, k1[i])
		}
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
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
			y_tmp[i] = y[i] + rk4_half_inc(h, k2[i])
		}
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				evaluations:    evals
				final_time:     t
				final_step:     h
			}, n, y, mut traj)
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
		for i := 0; i < n; i++ {
			yi := y[i] + rk4_step_inc(h, k1[i], k2[i], k3[i], k4[i])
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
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
		if ig.cfg.nan_policy == .reject && !slice_all_finite(y_tmp) {
			return build_ode_solution(SolveReport{
				status:         .non_finite
				accepted_steps: accepted
				rejected_steps: rejected
				evaluations:    evals
				final_time:     t
				final_step:     h_step
			}, n, y, mut traj)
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

		mut max_ratio := 0.0
		mut ssq := 0.0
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
			if ratio > max_ratio {
				if max_ratio > 0.0 {
					r := max_ratio / ratio
					ssq = ssq * (r * r) + 1.0
				} else {
					ssq = 1.0
				}
				max_ratio = ratio
			} else if max_ratio > 0.0 {
				r := ratio / max_ratio
				ssq += r * r
			}
		}
		err_norm := if force_reject {
			2.0
		} else if max_ratio == 0.0 {
			0.0
		} else {
			max_ratio * math.sqrt(ssq / f64(n))
		}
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
			mut next_h := math.max(ig.cfg.min_step, h_step * factor)
			if next_h >= h_step {
				prev_h := math.f64_from_bits(math.f64_bits(h_step) - u64(1))
				if prev_h < ig.cfg.min_step || prev_h >= h_step {
					return build_ode_solution(SolveReport{
						status:         .step_underflow
						accepted_steps: accepted
						rejected_steps: rejected
						evaluations:    evals
						final_time:     t
						final_step:     h_step
					}, n, y, mut traj)
				}
				next_h = prev_h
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

fn ie_exp_grow_compress8(mut exp_buf [8]f64, e_len int, term f64) int {
	if term == 0.0 {
		return e_len
	}
	mut q := term
	mut k := 0
	for i := 0; i < e_len; i++ {
		a := exp_buf[i]
		s := q + a
		v := s - q
		err := (q - (s - v)) + (a - v)
		if err != 0.0 && k < 8 {
			exp_buf[k] = err
			k++
		}
		q = s
	}
	if q != 0.0 && k < 8 {
		exp_buf[k] = q
		k++
	}
	if k <= 1 {
		return k
	}
	mut q_top := exp_buf[k - 1]
	mut bottom := k - 1
	for i := k - 2; i >= 0; i-- {
		a := exp_buf[i]
		s := q_top + a
		v := s - q_top
		err := (q_top - (s - v)) + (a - v)
		if err != 0.0 {
			exp_buf[bottom] = s
			bottom--
			q_top = err
		} else {
			q_top = s
		}
	}
	exp_buf[bottom] = q_top
	mut top := 0
	mut q_bot := exp_buf[bottom]
	for i := bottom + 1; i < k; i++ {
		a := exp_buf[i]
		s := a + q_bot
		v := s - a
		err := (a - (s - v)) + (q_bot - v)
		if err != 0.0 {
			exp_buf[top] = err
			top++
		}
		q_bot = s
	}
	if q_bot != 0.0 {
		exp_buf[top] = q_bot
		top++
	}
	return top
}

// ie_exact_residual evaluates the backward-Euler residual g = y_next - y_old - h * f_val
// exactly across the full IEEE-754 binary64 exponent span (including subnormal products,
// overflowed h*f that cancels with y_next - y_old, and huge-plus-subnormal triples) using
// frexp-anchored FMA multiplication and dynamically re-anchored 4-term Shewchuk expansions
// with Boldo-Melquiond rounding. Returns (val_f64, exact_sign, exact_ok).
fn ie_exact_residual(y_next f64, y_old f64, h f64, f_val f64) (f64, int, bool) {
	if !math.is_finite(y_next) || !math.is_finite(y_old) || !math.is_finite(h)
		|| !math.is_finite(f_val) {
		return y_next - y_old - h * f_val, 0, false
	}
	mut tm := [4]f64{}
	mut te := [4]int{}
	mut tn := 0
	if y_next != 0.0 {
		m1, e1 := math.frexp(y_next)
		tm[tn] = m1
		te[tn] = e1
		tn++
	}
	if y_old != 0.0 {
		m2, e2 := math.frexp(-y_old)
		tm[tn] = m2
		te[tn] = e2
		tn++
	}
	if h != 0.0 && f_val != 0.0 {
		mh, eh := math.frexp(-h)
		mf, ef := math.frexp(f_val)
		p_hi := mh * mf
		p_lo := math.fma(mh, mf, -p_hi)
		ep := eh + ef
		if p_hi != 0.0 {
			tm[tn] = p_hi
			te[tn] = ep
			tn++
		}
		if p_lo != 0.0 {
			tm[tn] = p_lo
			te[tn] = ep
			tn++
		}
	}
	if tn == 0 {
		return 0.0, 0, true
	}
	mut e_max := te[0]
	for i := 1; i < tn; i++ {
		if te[i] > e_max {
			e_max = te[i]
		}
	}
	mut sh := 500 - e_max
	mut exp_buf := [8]f64{}
	mut e_len := 0
	mut rem_m := [4]f64{}
	mut rem_e := [4]int{}
	mut rn := 0
	for i := 0; i < tn; i++ {
		if te[i] + sh >= -900 {
			e_len = ie_exp_grow_compress8(mut exp_buf, e_len, math.ldexp(tm[i], te[i] + sh))
		} else {
			rem_m[rn] = tm[i]
			rem_e[rn] = te[i]
			rn++
		}
	}
	mut rem_sign := 0
	if e_len == 0 {
		if rn == 0 {
			return 0.0, 0, true
		}
		mut rem_max := rem_e[0]
		for i := 1; i < rn; i++ {
			if rem_e[i] > rem_max {
				rem_max = rem_e[i]
			}
		}
		sh = 500 - rem_max
		for i := 0; i < rn; i++ {
			e_len = ie_exp_grow_compress8(mut exp_buf, e_len, math.ldexp(rem_m[i], rem_e[i] + sh))
		}
	} else if rn > 0 {
		mut rem_max := rem_e[0]
		for i := 1; i < rn; i++ {
			if rem_e[i] > rem_max {
				rem_max = rem_e[i]
			}
		}
		_, top_e := math.frexp(exp_buf[e_len - 1])
		top_true_e := top_e - sh
		if top_true_e <= rem_max + 110 {
			new_sh := 500 - rem_max
			dsh := new_sh - sh
			for i := 0; i < e_len; i++ {
				exp_buf[i] = math.ldexp(exp_buf[i], dsh)
			}
			sh = new_sh
			for i := 0; i < rn; i++ {
				e_len = ie_exp_grow_compress8(mut exp_buf, e_len, math.ldexp(rem_m[i],
					rem_e[i] + sh))
			}
		} else {
			mut rbuf := [8]f64{}
			mut rlen := 0
			rsh := 500 - rem_max
			for i := 0; i < rn; i++ {
				rlen = ie_exp_grow_compress8(mut rbuf, rlen, math.ldexp(rem_m[i], rem_e[i] + rsh))
			}
			if rlen > 0 {
				rem_sign = if rbuf[rlen - 1] < 0.0 { -1 } else { 1 }
			}
		}
	}
	if e_len == 0 {
		return 0.0, 0, true
	}
	top_v := exp_buf[e_len - 1]
	exact_sign := if top_v < 0.0 { -1 } else { 1 }
	mut rounded := top_v
	if e_len >= 2 {
		lo_v := exp_buf[e_len - 2]
		tail_s := if e_len >= 3 {
			if exp_buf[e_len - 3] < 0.0 { -1 } else { 1 }
		} else {
			rem_sign
		}
		s := top_v + lo_v
		v := s - top_v
		err := (top_v - (s - v)) + (lo_v - v)
		rounded = s
		if err != 0.0 && tail_s != 0 {
			adj := math.nextafter(s, if err > 0.0 { math.inf(1) } else { math.inf(-1) })
			half_gap := 0.5 * math.abs(adj - s)
			if math.abs(err) == half_gap
				&& ((err > 0.0 && tail_s > 0) || (err < 0.0 && tail_s < 0)) {
				rounded = adj
			}
		}
	}
	return math.ldexp(rounded, -sh), exact_sign, true
}

fn solve_ode_implicit_euler(ig Integrator, ctx &bctx.Context, problem &OdeProblem, mut y []f64, mut traj OdeTrajAcc) !OdeSolution {
	n := problem.n_dim
	j_len := checked_f64_workspace_len(n, n)!
	mut y_next := []f64{len: n, init: 0.0}
	mut f_next := []f64{len: n, init: 0.0}
	mut f_pert := []f64{len: n, init: 0.0}
	mut g_vec := []f64{len: n, init: 0.0}
	mut y_pert := []f64{len: n, init: 0.0}
	mut delta := []f64{len: n, init: 0.0}
	mut j_data := []f64{len: j_len, init: 0.0}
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
			gi, _, _ := ie_exact_residual(y_next[i], y[i], h, f_next[i])
			if ig.cfg.nan_policy == .reject && !math.is_finite(gi) {
				return build_ode_solution(SolveReport{
					status:         .non_finite
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			g_vec[i] = -gi
			g_norm = math.max(g_norm, math.abs(gi))
			y_norm = math.max(y_norm, math.abs(y_next[i]))
		}
		mut converged := ig.cfg.tol.is_satisfied(g_norm, 1.0 + y_norm)
		for _ in 0 .. ig.cfg.newton_max_iters {
			if converged {
				break
			}
			st_in := check_ctx_status(ctx)!
			if st_in != .unset {
				return build_ode_solution(SolveReport{
					status:         st_in
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			for j := 0; j < n; j++ {
				st_j := check_ctx_status(ctx)!
				if st_j != .unset {
					return build_ode_solution(SolveReport{
						status:         st_j
						accepted_steps: accepted
						evaluations:    evals
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
				for i := 0; i < n; i++ {
					y_pert[i] = y_next[i]
				}
				eps := ig.cfg.newton_fd_step * math.max(1.0, math.abs(y_next[j]))
				y_pert[j] += eps
				if ig.cfg.nan_policy == .reject && (!math.is_finite(eps) || !math.is_finite(y_pert[j])) {
					return build_ode_solution(SolveReport{
						status:         .non_finite
						accepted_steps: accepted
						evaluations:    evals
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
				actual_eps := y_pert[j] - y_next[j]
				if actual_eps == 0.0 || !math.is_finite(actual_eps) {
					return build_ode_solution(SolveReport{
						status:         .breakdown
						accepted_steps: accepted
						evaluations:    evals
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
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
					df_ij := (f_pert[i] - f_next[i]) / actual_eps
					j_val := (if i == j { 1.0 } else { 0.0 }) - h * df_ij
					if ig.cfg.nan_policy == .reject && !math.is_finite(j_val) {
						return build_ode_solution(SolveReport{
							status:         .non_finite
							accepted_steps: accepted
							evaluations:    evals
							final_time:     t
							final_step:     h
						}, n, y, mut traj)
					}
					j_data[i * n + j] = j_val
				}
			}
			st_sol := check_ctx_status(ctx)!
			if st_sol != .unset {
				return build_ode_solution(SolveReport{
					status:         st_sol
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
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
			st_post := check_ctx_status(ctx)!
			if st_post != .unset {
				return build_ode_solution(SolveReport{
					status:         st_post
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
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
			st_after_eval := check_ctx_status(ctx)!
			if st_after_eval != .unset {
				return build_ode_solution(SolveReport{
					status:         st_after_eval
					accepted_steps: accepted
					evaluations:    evals
					final_time:     t
					final_step:     h
				}, n, y, mut traj)
			}
			g_norm = 0.0
			y_norm = 0.0
			mut g0_sign := 0
			mut g0_sign_ok := false
			for i := 0; i < n; i++ {
				gi, gs, gok := ie_exact_residual(y_next[i], y[i], h, f_next[i])
				if ig.cfg.nan_policy == .reject && !math.is_finite(gi) {
					return build_ode_solution(SolveReport{
						status:         .non_finite
						accepted_steps: accepted
						evaluations:    evals
						final_time:     t
						final_step:     h
					}, n, y, mut traj)
				}
				if i == 0 {
					g0_sign = gs
					g0_sign_ok = gok
				}
				g_vec[i] = -gi
				g_norm = math.max(g_norm, math.abs(gi))
				y_norm = math.max(y_norm, math.abs(y_next[i]))
			}
			if ig.cfg.tol.is_satisfied(g_norm, 1.0 + y_norm) {
				converged = true
				break
			}
			// Scalar (n == 1) IVT root-bracketing acceptance at the float64 representational
			// rounding floor (requires continuous RHS f): when a stiff scalar residual cannot
			// drop below tol due to ULP quantization of y_next[0], certify a genuine root y*
			// within tol via exact compensated residual signs (ie_exact_residual) + IVT:
			// (1) applied step delta[0] and simplified Newton correction delta2[0] are <= 4 ULPs,
			// (2) |g(y_next[0])| <= 16 * |J[0,0]| * ulp(y_next[0]),
			// (3) a scaled probe y_pert[0] satisfies |y_pert[0] - y_next[0]| <= tol, has exact
			//     compensated residual sign opposite to g(y_next[0]) (or exact 0), and agrees
			//     with the linear model within 0.1*|s*g| + 16*row_floor.
			// For coupled systems (n > 1), finite black-box samples cannot certify a simultaneous
			// root when ||g||_inf > tol; strict residual convergence is required (fail closed).
			if n == 1 && g0_sign_ok && ig.cfg.tol.is_satisfied(d_norm, 1.0 + y_norm) {
				ulp_0 := math.abs(y_next[0]) * 2.220446049250313e-16
				row_floor := math.abs(j_data[0]) * ulp_0
				if math.abs(delta[0]) <= 4.0 * ulp_0 && math.is_finite(row_floor)
					&& math.abs(g_vec[0]) <= 16.0 * row_floor {
					lin_st2 := newton_linear_solve(1, j_data, g_vec, mut delta)!
					if lin_st2 == .unset {
						ad2 := math.abs(delta[0])
						if ad2 <= 4.0 * ulp_0 && ig.cfg.tol.is_satisfied(ad2, 1.0 + y_norm) {
							ratio_ulp := if ulp_0 > 0.0 { ad2 / ulp_0 } else { 0.0 }
							probe_scale := if ratio_ulp > 0.0 {
								math.max(2.0, 16.0 / ratio_ulp)
							} else {
								2.0
							}
							yp := y_next[0] + probe_scale * delta[0]
							bracket_w := math.abs(yp - y_next[0])
							if math.is_finite(yp)
								&& ig.cfg.tol.is_satisfied(bracket_w, 1.0 + y_norm) {
								y_pert[0] = yp
								st_pr := check_ctx_status(ctx)!
								if st_pr != .unset {
									return build_ode_solution(SolveReport{
										status:         st_pr
										accepted_steps: accepted
										evaluations:    evals
										final_time:     t
										final_step:     h
									}, n, y, mut traj)
								}
								rhs_ok := eval_ode_rhs_checked(problem, t_next, y_pert, mut f_pert,
									ig.cfg.nan_policy)!
								evals++
								st_after_pr := check_ctx_status(ctx)!
								if st_after_pr != .unset {
									return build_ode_solution(SolveReport{
										status:         st_after_pr
										accepted_steps: accepted
										evaluations:    evals
										final_time:     t
										final_step:     h
									}, n, y, mut traj)
								}
								if rhs_ok {
									gi_cur := -g_vec[0]
									gi_pr, pr_sign, pr_ok := ie_exact_residual(y_pert[0], y[0], h,
										f_pert[0])
									g_pred := (1.0 - probe_scale) * gi_cur
									band := 0.1 * math.abs(probe_scale * gi_cur) + 16.0 * row_floor
									if pr_ok && math.is_finite(gi_pr)
										&& (pr_sign == 0 || pr_sign != g0_sign)
										&& math.abs(gi_pr - g_pred) <= band {
										converged = true
										break
									}
								}
							}
						}
					}
				}
			}
			if d_norm == 0.0 {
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
		st_acc := check_ctx_status(ctx)!
		if st_acc != .unset {
			return build_ode_solution(SolveReport{
				status:         st_acc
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
