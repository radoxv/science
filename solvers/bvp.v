module solvers

import base.context as bctx
import base.errors
import math
import memory
import science.sparse

// Poisson1dRhsFn evaluates the forcing term `f(x)` in `-u''(x) = f(x)`.
pub type Poisson1dRhsFn = fn (x f64, user_data voidptr) !f64

// Poisson1dProblem defines the 1D Dirichlet boundary-value problem
// `-u''(x) = f(x)` on `[x0, x1]` with `u(x0) = u_left`, `u(x1) = u_right`
// discretized over `interior_nodes` uniform interior grid points.
pub struct Poisson1dProblem {
pub:
	x0             f64
	x1             f64
	u_left         f64
	u_right        f64
	interior_nodes int
	rhs            Poisson1dRhsFn = unsafe { nil }
	user_data      voidptr
}

// validate verifies domain ordering, finite boundary values, positive grid size,
// checked integer representation bounds (`N + 2` nodes and `3*N - 2` entries), and non-nil rhs.
pub fn (p Poisson1dProblem) validate() ! {
	if !math.is_finite(p.x0) || !math.is_finite(p.x1) || !math.is_finite(p.u_left)
		|| !math.is_finite(p.u_right) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'poisson 1d bounds must be finite')
	}
	if p.x1 <= p.x0 || p.interior_nodes <= 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'invalid poisson 1d domain or grid size')
	}
	n_u64 := u64(p.interior_nodes)
	if n_u64 > (u64(max_int) - 2) / 3 {
		return errors.new_literal(err_overflow, .invalid_input, 'poisson 1d grid size overflows sparse entry count')
	}
	nnz := 3 * p.interior_nodes - 2
	if !memory.check_array_metadata_cap(nnz, u64(sizeof(f64)))
		|| !memory.check_array_metadata_cap(p.interior_nodes + 2, u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'poisson 1d grid size overflows buffer byte capacity')
	}
	if p.rhs == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'poisson 1d rhs callback cannot be nil')
	}
}

// Poisson1dSolution owns the report, grid coordinates, and nodal values
// (including boundary endpoints `u(x0)` and `u(x1)`) of a 1D Poisson BVP solve.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Poisson1dSolution {
mut:
	rep         SolveReport
	n_nodes     int
	grid_h      f64
	x_buf       memory.Buffer[f64]
	u_buf       memory.Buffer[f64]
	has_bufs    bool
	initialized bool
}

// is_valid reports whether s holds a live Poisson1dSolution.
pub fn (s &Poisson1dSolution) is_valid() bool {
	return s.initialized && s.rep.status != .unset
}

// report returns the underlying linear SolveReport.
pub fn (s &Poisson1dSolution) report() SolveReport {
	return if s.is_valid() { s.rep } else { SolveReport{} }
}

// node_count returns total grid nodes `interior_nodes + 2` (0 if uninitialized).
pub fn (s &Poisson1dSolution) node_count() int {
	return if s.is_valid() { s.n_nodes } else { 0 }
}

// spacing returns the uniform grid spacing `h` (0.0 if uninitialized).
pub fn (s &Poisson1dSolution) spacing() f64 {
	return if s.is_valid() { s.grid_h } else { 0.0 }
}

// copy_values_into copies all `node_count()` coordinates and nodal values into `dst_x` and `dst_u`.
pub fn (s &Poisson1dSolution) copy_values_into(mut dst_x []f64, mut dst_u []f64) !int {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized poisson 1d solution')
	}
	if !s.rep.has_solution() || !s.has_bufs {
		return errors.new_literal(err_no_solution, .invalid_input, 'poisson 1d solve did not converge')
	}
	if dst_x.len != s.n_nodes || dst_u.len != s.n_nodes {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'poisson 1d destination slice length mismatch')
	}
	for i := 0; i < s.n_nodes; i++ {
		dst_x[i] = s.x_buf.at(i) or { return map_alloc_error(err) }
		dst_u[i] = s.u_buf.at(i) or { return map_alloc_error(err) }
	}
	return s.n_nodes
}

// destroy releases owned grid buffers idempotently.
pub fn (mut s Poisson1dSolution) destroy() {
	if s.has_bufs {
		s.x_buf.destroy()
		s.u_buf.destroy()
	}
	s = Poisson1dSolution{}
}

// assemble_poisson_1d_into builds the SPD tridiagonal `sparse.Csr` matrix and writes
// the right-hand-side vector into `dst` (length == `prob.interior_nodes`) error-atomically.
pub fn assemble_poisson_1d_into(prob Poisson1dProblem, mut dst []f64) !sparse.Csr {
	prob.validate()!
	n := prob.interior_nodes
	if dst.len != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'poisson 1d rhs destination length mismatch')
	}
	h := (prob.x1 - prob.x0) / f64(n + 1)
	if !math.is_finite(h) || h <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'poisson 1d grid spacing overflows or is non-positive')
	}
	inv_h := 1.0 / h
	inv_h2 := inv_h * inv_h
	diag := 2.0 * inv_h2
	if !math.is_finite(inv_h) || !math.is_finite(inv_h2) || !math.is_finite(diag) || inv_h2 == 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'poisson 1d grid spacing squared overflows or underflows to zero')
	}
	mut rhs_tmp := []f64{len: n, init: 0.0}
	defer {
		unsafe { rhs_tmp.free() }
	}
	for i := 0; i < n; i++ {
		xi := prob.x0 + f64(i + 1) * h
		fi := prob.rhs(xi, prob.user_data) or {
			errors.destroy_error(err)
			return errors.new_literal(err_callback_failed, .unavailable, 'poisson 1d rhs callback failed')
		}
		if !math.is_finite(fi) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'poisson 1d rhs returned non-finite value')
		}
		rhs_tmp[i] = fi
	}
	left_term := prob.u_left * inv_h2
	right_term := prob.u_right * inv_h2
	if !math.is_finite(left_term) || !math.is_finite(right_term) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite poisson 1d boundary contribution')
	}
	if n == 1 {
		rhs_tmp[0] = sum3_compensated(rhs_tmp[0], left_term, right_term)!
	} else {
		rhs_tmp[0] += left_term
		rhs_tmp[n - 1] += right_term
	}
	if !math.is_finite(rhs_tmp[0]) || !math.is_finite(rhs_tmp[n - 1]) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite poisson 1d boundary contribution')
	}

	nnz := 3 * n - 2
	mut rp := []int{len: n + 1, init: 0}
	mut ci := []int{len: nnz, init: 0}
	mut vals := []f64{len: nnz, init: 0.0}
	defer {
		unsafe {
			rp.free()
			ci.free()
			vals.free()
		}
	}
	off := -inv_h2
	mut pos := 0
	for i := 0; i < n; i++ {
		rp[i] = pos
		if i > 0 {
			ci[pos] = i - 1
			vals[pos] = off
			pos++
		}
		ci[pos] = i
		vals[pos] = diag
		pos++
		if i < n - 1 {
			ci[pos] = i + 1
			vals[pos] = off
			pos++
		}
	}
	rp[n] = pos
	csr := sparse.new_csr(n, n, rp, ci, vals, .reject) or { return map_sparse_err(err) }
	for i := 0; i < n; i++ {
		dst[i] = rhs_tmp[i]
	}
	return csr
}

// solve_poisson_1d assembles and solves the 1D Dirichlet Poisson BVP using `linear_cfg`.
pub fn solve_poisson_1d(ctx &bctx.Context, prob Poisson1dProblem, linear_cfg LinearSolveConfig) !Poisson1dSolution {
	prob.validate()!
	linear_cfg.validate()!
	n := prob.interior_nodes
	h := (prob.x1 - prob.x0) / f64(n + 1)
	n_nodes := n + 2
	mut rhs := []f64{len: n, init: 0.0}
	mut u_int := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			rhs.free()
			u_int.free()
		}
	}
	mut a := assemble_poisson_1d_into(prob, mut rhs)!
	mut a_arr := [a]
	defer {
		a_arr[0].destroy()
		unsafe { a_arr.free() }
	}
	solver := new_linear_solver(linear_cfg)!
	a_ptr := unsafe { &a_arr[0] }
	rep := solver.solve_into(ctx, a_ptr, rhs, mut u_int)!
	if !rep.has_solution() {
		return Poisson1dSolution{
			rep:         rep
			n_nodes:     n_nodes
			grid_h:      h
			has_bufs:    false
			initialized: true
		}
	}
	mut x_buf := alloc_buf[f64](n_nodes)!
	mut ok := false
	defer {
		if !ok {
			x_buf.destroy()
		}
	}
	mut u_buf := alloc_buf[f64](n_nodes)!
	defer {
		if !ok {
			u_buf.destroy()
		}
	}
	x_buf.set(0, prob.x0) or { return map_alloc_error(err) }
	u_buf.set(0, prob.u_left) or { return map_alloc_error(err) }
	for i := 0; i < n; i++ {
		x_buf.set(i + 1, prob.x0 + f64(i + 1) * h) or { return map_alloc_error(err) }
		u_buf.set(i + 1, u_int[i]) or { return map_alloc_error(err) }
	}
	x_buf.set(n + 1, prob.x1) or { return map_alloc_error(err) }
	u_buf.set(n + 1, prob.u_right) or { return map_alloc_error(err) }
	ok = true
	return Poisson1dSolution{
		rep:         rep
		n_nodes:     n_nodes
		grid_h:      h
		x_buf:       x_buf
		u_buf:       u_buf
		has_bufs:    true
		initialized: true
	}
}
