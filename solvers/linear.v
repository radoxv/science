module solvers

import base.context as bctx
import base.errors
import kernels
import math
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

fn map_sparse_err(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		sparse.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse operand')
		}
		sparse.err_shape_mismatch, sparse.err_invalid_shape {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'sparse shape mismatch')
		}
		sparse.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlapping operand denied')
		}
		sparse.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sparse value')
		}
		else {
			errors.new_literal(err_invalid_policy, .invalid_input, 'sparse operation failed')
		}
	}
}

fn csr_true_residual(a &sparse.Csr, x []f64, b []f64, nan_policy kernels.NanPolicy) !f64 {
	res := a.residual_l2(x, b, nan_policy) or { return map_sparse_err(err) }
	return res
}

fn apply_opt_precond(has_precond bool, precond_ptr voidptr, r []f64, mut z []f64) !bool {
	if !has_precond {
		for i := 0; i < r.len; i++ {
			z[i] = r[i]
		}
		return true
	}
	precond := unsafe { &sparse.Preconditioner(precond_ptr) }
	precond.apply_into(r, mut z, .forbid_overlap) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == sparse.err_nan_or_inf {
			return false
		}
		return errors.new_literal(err_singular_system, .invalid_input, 'preconditioner apply failed')
	}
	return true
}

fn cg_exp_grow_compress(mut e []f64, e_len int, b f64) int {
	if b == 0.0 {
		return e_len
	}
	mut q := b
	mut k := 0
	for i := 0; i < e_len; i++ {
		a := e[i]
		s := q + a
		v := s - q
		err := (q - (s - v)) + (a - v)
		if err != 0.0 && k < e.len {
			e[k] = err
			k++
		}
		q = s
	}
	if q != 0.0 && k < e.len {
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
		err := (q_top - (s - v)) + (a - v)
		if err != 0.0 {
			e[bottom] = s
			bottom--
			q_top = err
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
		err := (a - (s - v)) + (q_bot - v)
		if err != 0.0 {
			e[top] = err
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

// cg_exact_curvature_is_positive decides the exact mathematical sign of p^T A p
// (treating stored binary64 entries of A and p as exact rationals) using FMA
// error-free triple products and exponent-banded Shewchuk expansions across the
// full IEEE-754 binary64 exponent span. Returns true iff exact p^T A p > 0 so
// CG classifies rounding/underflow cancellation on SPD systems as .breakdown
// and true non-positive curvature (<= 0) as .not_spd.
fn cg_exact_curvature_is_positive(a &sparse.Csr, p []f64) bool {
	n := p.len
	if n <= 0 {
		return false
	}
	mut row_cols := []int{len: n, init: 0}
	mut row_vals := []f64{len: n, init: 0.0}
	mut exp_buf := []f64{len: 64, init: 0.0}
	defer {
		unsafe {
			row_cols.free()
			row_vals.free()
			exp_buf.free()
		}
	}
	mut e_cap := 1000000
	mut e_len := 0
	mut cur_shift := 0
	for _ in 0 .. 12 {
		// Find maximum triple-product exponent e_tot < e_cap among all nonzero (i, j) terms.
		mut has_term := false
		mut band_max := -1000000
		for i := 0; i < n; i++ {
			pi := p[i]
			if pi == 0.0 {
				continue
			}
			if !math.is_finite(pi) {
				return false
			}
			_, ei := math.frexp(pi)
			cnt := a.copy_row_into(mut row_cols, mut row_vals, i) or {
				errors.destroy_error(err)
				return false
			}
			for k := 0; k < cnt; k++ {
				j := row_cols[k]
				aij := row_vals[k]
				pj := p[j]
				if aij == 0.0 || pj == 0.0 {
					continue
				}
				if !math.is_finite(aij) || !math.is_finite(pj) {
					return false
				}
				_, ej := math.frexp(pj)
				_, ea := math.frexp(aij)
				et := ei + ej + ea
				if et < e_cap && (!has_term || et > band_max) {
					has_term = true
					band_max = et
				}
			}
		}
		if !has_term {
			return e_len > 0 && exp_buf[e_len - 1] > 0.0
		}
		// If the accumulated expansion already dominates all remaining terms (< band_max),
		// its top limb strictly determines the exact sign of p^T A p.
		if e_len > 0 {
			_, top_e := math.frexp(exp_buf[e_len - 1])
			top_true_exp := top_e - cur_shift
			if top_true_exp > band_max + 64 {
				return exp_buf[e_len - 1] > 0.0
			}
		}
		new_shift := 500 - band_max
		if e_len > 0 {
			delta_sh := new_shift - cur_shift
			for i := 0; i < e_len; i++ {
				exp_buf[i] = math.ldexp(exp_buf[i], delta_sh)
			}
		}
		cur_shift = new_shift
		band_lo := band_max - 850
		mut has_below := false
		mut next_max := -1000000
		for i := 0; i < n; i++ {
			pi := p[i]
			if pi == 0.0 {
				continue
			}
			mi, ei := math.frexp(pi)
			cnt := a.copy_row_into(mut row_cols, mut row_vals, i) or {
				errors.destroy_error(err)
				return false
			}
			for k := 0; k < cnt; k++ {
				j := row_cols[k]
				aij := row_vals[k]
				pj := p[j]
				if aij == 0.0 || pj == 0.0 {
					continue
				}
				mj, ej := math.frexp(pj)
				ma, ea := math.frexp(aij)
				et := ei + ej + ea
				if et >= e_cap {
					continue
				}
				if et < band_lo {
					if !has_below || et > next_max {
						has_below = true
						next_max = et
					}
					continue
				}
				// Exact 4-part triple product: (mi * mj) * ma with FMA (all normal in [-1, 1]).
				u_hi := mi * mj
				u_lo := math.fma(mi, mj, -u_hi)
				v1_hi := u_hi * ma
				v1_lo := math.fma(u_hi, ma, -v1_hi)
				v2_hi := u_lo * ma
				v2_lo := math.fma(u_lo, ma, -v2_hi)
				sh := et + cur_shift
				e_len = cg_exp_grow_compress(mut exp_buf, e_len, math.ldexp(v1_hi, sh))
				e_len = cg_exp_grow_compress(mut exp_buf, e_len, math.ldexp(v1_lo, sh))
				e_len = cg_exp_grow_compress(mut exp_buf, e_len, math.ldexp(v2_hi, sh))
				e_len = cg_exp_grow_compress(mut exp_buf, e_len, math.ldexp(v2_lo, sh))
			}
		}
		if !has_below {
			return e_len > 0 && exp_buf[e_len - 1] > 0.0
		}
		if e_len > 0 {
			_, top_e := math.frexp(exp_buf[e_len - 1])
			top_true_exp := top_e - cur_shift
			if top_true_exp > next_max + 64 {
				return exp_buf[e_len - 1] > 0.0
			}
		}
		e_cap = band_lo
	}
	return e_len > 0 && exp_buf[e_len - 1] > 0.0
}

fn solve_cg_impl(s LinearSolver, ctx &bctx.Context, a &sparse.Csr, has_precond bool, precond_ptr voidptr, b []f64, mut x []f64, norm_b f64, init_res f64, init_rel f64, mut dst []f64) !SolveReport {
	n := x.len
	spmv_cfg := sparse.SpMvConfig{
		fp_mode:      s.cfg.fp_mode
		nan_policy:   s.cfg.nan_policy
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         0.0
	}
	mut r := []f64{len: n, init: 0.0}
	mut z := []f64{len: n, init: 0.0}
	mut p := []f64{len: n, init: 0.0}
	mut ap := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			r.free()
			z.free()
			p.free()
			ap.free()
		}
	}
	a.mul_vec_into(x, mut ap, spmv_cfg) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == sparse.err_nan_or_inf {
			return SolveReport{
				status:       .non_finite
				residual_l2:  init_res
				rel_residual: init_rel
			}
		}
		return errors.new_literal(err_invalid_problem, .invalid_input, 'spmv failed in cg')
	}
	for i := 0; i < n; i++ {
		r[i] = b[i] - ap[i]
	}
	if !apply_opt_precond(has_precond, precond_ptr, r, mut z)! {
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	for i := 0; i < n; i++ {
		p[i] = z[i]
	}
	mut rz := dot_f64(r, z, s.cfg.nan_policy) or {
		errors.destroy_error(err)
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	if !math.is_finite(rz) {
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	if rz < 0.0 {
		return SolveReport{
			status:       .not_spd
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	if rz == 0.0 {
		return SolveReport{
			status:       .breakdown
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	mut last_res := init_res
	mut last_rel := init_rel
	mut evals := 1
	for iter := 1; iter <= s.cfg.max_iters; iter++ {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return SolveReport{
				status:       st
				iterations:   iter - 1
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		a.mul_vec_into(p, mut ap, spmv_cfg) or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == sparse.err_nan_or_inf {
				return SolveReport{
					status:       .non_finite
					iterations:   iter
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			return errors.new_literal(err_invalid_problem, .invalid_input, 'spmv failed in cg')
		}
		evals++
		p_ap := dot_f64(p, ap, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if !math.is_finite(p_ap) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if p_ap <= 0.0 {
			is_exact_pos := cg_exact_curvature_is_positive(a, p)
			return SolveReport{
				status:       if is_exact_pos { SolveStatus.breakdown } else { SolveStatus.not_spd }
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		alpha := rz / p_ap
		if !math.is_finite(alpha) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		res := csr_true_residual(a, x, b, s.cfg.nan_policy) or {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == err_nan_or_inf {
				return SolveReport{
					status:       .non_finite
					iterations:   iter
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			return errors.new_literal(err_invalid_problem, .invalid_input, 'residual check failed in cg')
		}
		rel := if norm_b > 0.0 { res / norm_b } else { res }
		last_res = res
		last_rel = rel
		if s.cfg.tol.is_satisfied(res, norm_b) {
			for i := 0; i < n; i++ {
				dst[i] = x[i]
			}
			return SolveReport{
				status:       .converged
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		if !apply_opt_precond(has_precond, precond_ptr, r, mut z)! {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		rz_new := dot_f64(r, z, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		if !math.is_finite(rz_new) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		if rz_new < 0.0 {
			return SolveReport{
				status:       .not_spd
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		if rz_new == 0.0 {
			return SolveReport{
				status:       .breakdown
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		beta := rz_new / rz
		if !math.is_finite(beta) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		for i := 0; i < n; i++ {
			p[i] = z[i] + beta * p[i]
		}
		rz = rz_new
	}
	return SolveReport{
		status:       .max_iterations
		iterations:   s.cfg.max_iters
		evaluations:  evals
		residual_l2:  last_res
		rel_residual: last_rel
	}
}

fn solve_bicgstab_impl(s LinearSolver, ctx &bctx.Context, a &sparse.Csr, has_precond bool, precond_ptr voidptr, b []f64, mut x []f64, norm_b f64, init_res f64, init_rel f64, mut dst []f64) !SolveReport {
	n := x.len
	spmv_cfg := sparse.SpMvConfig{
		fp_mode:      s.cfg.fp_mode
		nan_policy:   s.cfg.nan_policy
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         0.0
	}
	mut r := []f64{len: n, init: 0.0}
	mut r_hat := []f64{len: n, init: 0.0}
	mut p := []f64{len: n, init: 0.0}
	mut y := []f64{len: n, init: 0.0}
	mut v := []f64{len: n, init: 0.0}
	mut s_vec := []f64{len: n, init: 0.0}
	mut z := []f64{len: n, init: 0.0}
	mut t := []f64{len: n, init: 0.0}
	mut x_half := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			r.free()
			r_hat.free()
			p.free()
			y.free()
			v.free()
			s_vec.free()
			z.free()
			t.free()
			x_half.free()
		}
	}
	a.mul_vec_into(x, mut v, spmv_cfg) or {
		errors.destroy_error(err)
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	for i := 0; i < n; i++ {
		ri := b[i] - v[i]
		r[i] = ri
		r_hat[i] = ri
		p[i] = ri
	}
	r0_norm := norm_l2_f64(r, s.cfg.nan_policy) or {
		errors.destroy_error(err)
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	if !math.is_finite(r0_norm) {
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	if r0_norm > 0.0 {
		inv_r0 := 1.0 / r0_norm
		if math.is_finite(inv_r0) {
			for i := 0; i < n; i++ {
				r_hat[i] *= inv_r0
			}
		} else {
			scale_up := math.ldexp(1.0, 500)
			for i := 0; i < n; i++ {
				r_hat[i] *= scale_up
			}
			sn := norm_l2_f64(r_hat, s.cfg.nan_policy) or {
				errors.destroy_error(err)
				1.0
			}
			if sn > 0.0 && math.is_finite(sn) && math.is_finite(1.0 / sn) {
				inv_sn := 1.0 / sn
				for i := 0; i < n; i++ {
					r_hat[i] *= inv_sn
				}
			}
		}
	}
	mut rho := dot_f64(r_hat, r, s.cfg.nan_policy) or {
		errors.destroy_error(err)
		return SolveReport{
			status:       .non_finite
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}
	mut last_res := init_res
	mut last_rel := init_rel
	mut evals := 1
	for iter := 1; iter <= s.cfg.max_iters; iter++ {
		st := check_ctx_status(ctx)!
		if st != .unset {
			return SolveReport{
				status:       st
				iterations:   iter - 1
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if !math.is_finite(rho) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if rho == 0.0 {
			return SolveReport{
				status:       .breakdown
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if !apply_opt_precond(has_precond, precond_ptr, p, mut y)! {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		a.mul_vec_into(y, mut v, spmv_cfg) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		evals++
		r_hat_v := dot_f64(r_hat, v, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if !math.is_finite(r_hat_v) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if r_hat_v == 0.0 {
			return SolveReport{
				status:       .breakdown
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		alpha := rho / r_hat_v
		if !math.is_finite(alpha) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		for i := 0; i < n; i++ {
			x_half[i] = x[i] + alpha * y[i]
			s_vec[i] = r[i] - alpha * v[i]
		}
		res_h := csr_true_residual(a, x_half, b, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		rel_h := if norm_b > 0.0 { res_h / norm_b } else { res_h }
		if s.cfg.tol.is_satisfied(res_h, norm_b) {
			for i := 0; i < n; i++ {
				dst[i] = x_half[i]
			}
			return SolveReport{
				status:       .converged
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		if !apply_opt_precond(has_precond, precond_ptr, s_vec, mut z)! {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		a.mul_vec_into(z, mut t, spmv_cfg) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		evals++
		tt := dot_f64(t, t, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		if !math.is_finite(tt) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		if tt == 0.0 {
			return SolveReport{
				status:       .breakdown
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		ts := dot_f64(t, s_vec, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		omega := ts / tt
		if !math.is_finite(omega) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		for i := 0; i < n; i++ {
			x[i] = x_half[i] + omega * z[i]
			r[i] = s_vec[i] - omega * t[i]
		}
		res := csr_true_residual(a, x, b, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res_h
				rel_residual: rel_h
			}
		}
		rel := if norm_b > 0.0 { res / norm_b } else { res }
		last_res = res
		last_rel = rel
		if s.cfg.tol.is_satisfied(res, norm_b) {
			for i := 0; i < n; i++ {
				dst[i] = x[i]
			}
			return SolveReport{
				status:       .converged
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		if omega == 0.0 {
			return SolveReport{
				status:       .breakdown
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		rho_new := dot_f64(r_hat, r, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		beta := (rho_new / rho) * (alpha / omega)
		if !math.is_finite(beta) {
			return SolveReport{
				status:       .non_finite
				iterations:   iter
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
		rho = rho_new
		for i := 0; i < n; i++ {
			p[i] = r[i] + beta * (p[i] - omega * v[i])
		}
	}
	return SolveReport{
		status:       .max_iterations
		iterations:   s.cfg.max_iters
		evaluations:  evals
		residual_l2:  last_res
		rel_residual: last_rel
	}
}

fn solve_gmres_impl(s LinearSolver, ctx &bctx.Context, a &sparse.Csr, has_precond bool, precond_ptr voidptr, b []f64, mut x []f64, norm_b f64, init_res f64, init_rel f64, mut dst []f64) !SolveReport {
	n := x.len
	m := if s.cfg.restart_dim > n { n } else { s.cfg.restart_dim }
	if m == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'gmres workspace size overflow')
	}
	v_len := checked_f64_workspace_len(m + 1, n)!
	h_len := checked_f64_workspace_len(m + 1, m)!
	spmv_cfg := sparse.SpMvConfig{
		fp_mode:      s.cfg.fp_mode
		nan_policy:   s.cfg.nan_policy
		alias_policy: .forbid_overlap
		alpha:        1.0
		beta:         0.0
	}
	mut v_basis := []f64{len: v_len, init: 0.0}
	mut h_mat := []f64{len: h_len, init: 0.0}
	mut cs := []f64{len: m, init: 0.0}
	mut sn := []f64{len: m, init: 0.0}
	mut g := []f64{len: m + 1, init: 0.0}
	mut y_sol := []f64{len: m, init: 0.0}
	mut w := []f64{len: n, init: 0.0}
	mut z := []f64{len: n, init: 0.0}
	mut r := []f64{len: n, init: 0.0}
	mut dx := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			v_basis.free()
			h_mat.free()
			cs.free()
			sn.free()
			g.free()
			y_sol.free()
			w.free()
			z.free()
			r.free()
			dx.free()
		}
	}

	mut total_iters := 0
	mut evals := 1
	mut last_res := init_res
	mut last_rel := init_rel

	for total_iters < s.cfg.max_iters {
		st0 := check_ctx_status(ctx)!
		if st0 != .unset {
			return SolveReport{
				status:       st0
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		a.mul_vec_into(x, mut w, spmv_cfg) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		for i := 0; i < n; i++ {
			r[i] = b[i] - w[i]
		}
		mut beta := norm_l2_f64(r, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if !math.is_finite(beta) {
			return SolveReport{
				status:       .non_finite
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		if s.cfg.tol.is_satisfied(beta, norm_b) {
			true_res := csr_true_residual(a, x, b, s.cfg.nan_policy) or {
				errors.destroy_error(err)
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			evals++
			true_rel := if norm_b > 0.0 { true_res / norm_b } else { true_res }
			last_res = true_res
			last_rel = true_rel
			if s.cfg.tol.is_satisfied(true_res, norm_b) {
				for i := 0; i < n; i++ {
					dst[i] = x[i]
				}
				return SolveReport{
					status:       .converged
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  true_res
					rel_residual: true_rel
				}
			}
			strict_spmv := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   s.cfg.nan_policy
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         0.0
			}
			a.mul_vec_into(x, mut w, strict_spmv) or {
				errors.destroy_error(err)
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			evals++
			for i := 0; i < n; i++ {
				r[i] = b[i] - w[i]
			}
			beta = norm_l2_f64(r, s.cfg.nan_policy) or {
				errors.destroy_error(err)
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			if !math.is_finite(beta) {
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			if beta == 0.0 {
				return SolveReport{
					status:       .breakdown
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
		} else {
			rel_outer := if norm_b > 0.0 { beta / norm_b } else { beta }
			last_res = beta
			last_rel = rel_outer
		}
		if math.is_finite(1.0 / beta) {
			inv_beta := 1.0 / beta
			for i := 0; i < n; i++ {
				v_basis[i] = r[i] * inv_beta
			}
		} else {
			scale_up := math.ldexp(1.0, 500)
			for i := 0; i < n; i++ {
				r[i] *= scale_up
			}
			beta_s := norm_l2_f64(r, s.cfg.nan_policy) or {
				errors.destroy_error(err)
				0.0
			}
			if beta_s <= 0.0 || !math.is_finite(beta_s) || !math.is_finite(1.0 / beta_s) {
				return SolveReport{
					status:       .breakdown
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			inv_bs := 1.0 / beta_s
			for i := 0; i < n; i++ {
				v_basis[i] = r[i] * inv_bs
			}
		}
		g[0] = beta
		for i := 1; i <= m; i++ {
			g[i] = 0.0
		}

		mut k_done := 0
		for j := 0; j < m && total_iters < s.cfg.max_iters; j++ {
			st := check_ctx_status(ctx)!
			if st != .unset {
				return SolveReport{
					status:       st
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			total_iters++
			k_done = j + 1
			j_off := j * n
			for i := 0; i < n; i++ {
				r[i] = v_basis[j_off + i]
			}
			if !apply_opt_precond(has_precond, precond_ptr, r, mut z)! {
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			a.mul_vec_into(z, mut w, spmv_cfg) or {
				errors.destroy_error(err)
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			evals++
			for i := 0; i <= j; i++ {
				i_off := i * n
				mut hij := 0.0
				for l := 0; l < n; l++ {
					hij += w[l] * v_basis[i_off + l]
				}
				h_mat[i * m + j] = hij
				for l := 0; l < n; l++ {
					w[l] -= hij * v_basis[i_off + l]
				}
			}
			h_next := norm_l2_f64(w, s.cfg.nan_policy) or {
				errors.destroy_error(err)
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			if !math.is_finite(h_next) {
				return SolveReport{
					status:       .non_finite
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			h_mat[(j + 1) * m + j] = h_next
			if h_next > 0.0 {
				jp1_off := (j + 1) * n
				inv_hn := 1.0 / h_next
				if math.is_finite(inv_hn) {
					for l := 0; l < n; l++ {
						v_basis[jp1_off + l] = w[l] * inv_hn
					}
				} else {
					for l := 0; l < n; l++ {
						vn := w[l] / h_next
						if !math.is_finite(vn) {
							return SolveReport{
								status:       .breakdown
								iterations:   total_iters
								evaluations:  evals
								residual_l2:  last_res
								rel_residual: last_rel
							}
						}
						v_basis[jp1_off + l] = vn
					}
				}
			}
			for i := 0; i < j; i++ {
				temp := cs[i] * h_mat[i * m + j] + sn[i] * h_mat[(i + 1) * m + j]
				h_mat[(i + 1) * m + j] = -sn[i] * h_mat[i * m + j] + cs[i] * h_mat[(i + 1) * m + j]
				h_mat[i * m + j] = temp
			}
			hjj := h_mat[j * m + j]
			hj1j := h_mat[(j + 1) * m + j]
			denom := math.hypot(hjj, hj1j)
			if denom == 0.0 || !math.is_finite(denom) {
				return SolveReport{
					status:       .breakdown
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			cs[j] = hjj / denom
			sn[j] = hj1j / denom
			h_mat[j * m + j] = cs[j] * hjj + sn[j] * hj1j
			h_mat[(j + 1) * m + j] = 0.0
			gj := g[j]
			g[j] = cs[j] * gj
			g[j + 1] = -sn[j] * gj

			est_res := math.abs(g[j + 1])
			if s.cfg.tol.is_satisfied(est_res, norm_b) || h_next == 0.0 {
				break
			}
		}
		if k_done == 0 {
			break
		}
		for i := k_done - 1; i >= 0; i-- {
			mut sum := g[i]
			for k := i + 1; k < k_done; k++ {
				sum -= h_mat[i * m + k] * y_sol[k]
			}
			diag := h_mat[i * m + i]
			if diag == 0.0 || !math.is_finite(diag) {
				return SolveReport{
					status:       .breakdown
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			val := sum / diag
			if !math.is_finite(val) {
				return SolveReport{
					status:       .breakdown
					iterations:   total_iters
					evaluations:  evals
					residual_l2:  last_res
					rel_residual: last_rel
				}
			}
			y_sol[i] = val
		}
		for l := 0; l < n; l++ {
			w[l] = 0.0
		}
		for i := 0; i < k_done; i++ {
			yi := y_sol[i]
			i_off := i * n
			for l := 0; l < n; l++ {
				w[l] += yi * v_basis[i_off + l]
			}
		}
		if !apply_opt_precond(has_precond, precond_ptr, w, mut dx)! {
			return SolveReport{
				status:       .non_finite
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		for l := 0; l < n; l++ {
			x[l] += dx[l]
		}
		res := csr_true_residual(a, x, b, s.cfg.nan_policy) or {
			errors.destroy_error(err)
			return SolveReport{
				status:       .non_finite
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  last_res
				rel_residual: last_rel
			}
		}
		rel := if norm_b > 0.0 { res / norm_b } else { res }
		last_res = res
		last_rel = rel
		if s.cfg.tol.is_satisfied(res, norm_b) {
			for l := 0; l < n; l++ {
				dst[l] = x[l]
			}
			return SolveReport{
				status:       .converged
				iterations:   total_iters
				evaluations:  evals
				residual_l2:  res
				rel_residual: rel
			}
		}
	}
	return SolveReport{
		status:       .max_iterations
		iterations:   total_iters
		evaluations:  evals
		residual_l2:  last_res
		rel_residual: last_rel
	}
}

fn solve_linear_impl(s LinearSolver, ctx &bctx.Context, a &sparse.Csr, has_precond bool, precond_ptr voidptr, b []f64, mut dst []f64) !SolveReport {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized linear solver')
	}
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized sparse matrix')
	}
	n := a.rows()
	if a.cols() != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'linear solver requires square matrix')
	}
	if b.len != n || dst.len != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'linear solver vector length mismatch')
	}
	if has_precond {
		precond := unsafe { &sparse.Preconditioner(precond_ptr) }
		if !precond.is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized preconditioner')
		}
		if precond.dim() != n {
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'preconditioner dimension mismatch')
		}
	}
	check_slice_overlap_f64(b, dst, s.cfg.alias_policy)!
	validate_finite_slice(b, s.cfg.nan_policy)!
	if s.cfg.initial_guess_mode == .from_dst {
		validate_finite_slice(dst, s.cfg.nan_policy)!
	}
	ctx_st0 := check_ctx_status(ctx)!
	if ctx_st0 != .unset {
		return SolveReport{
			status: ctx_st0
		}
	}

	mut x := []f64{len: n, init: 0.0}
	defer {
		unsafe { x.free() }
	}
	if s.cfg.initial_guess_mode == .from_dst {
		for i := 0; i < n; i++ {
			x[i] = dst[i]
		}
	}
	norm_b := norm_l2_f64(b, s.cfg.nan_policy)!
	init_res := csr_true_residual(a, x, b, s.cfg.nan_policy)!
	init_rel := if norm_b > 0.0 { init_res / norm_b } else { init_res }
	if s.cfg.tol.is_satisfied(init_res, norm_b) {
		for i := 0; i < n; i++ {
			dst[i] = x[i]
		}
		return SolveReport{
			status:       .converged
			iterations:   0
			evaluations:  1
			residual_l2:  init_res
			rel_residual: init_rel
		}
	}

	return match s.cfg.method {
		.cg {
			solve_cg_impl(s, ctx, a, has_precond, precond_ptr, b, mut x, norm_b, init_res,
				init_rel, mut dst)
		}
		.bicgstab {
			solve_bicgstab_impl(s, ctx, a, has_precond, precond_ptr, b, mut x, norm_b,
				init_res, init_rel, mut dst)
		}
		.gmres {
			solve_gmres_impl(s, ctx, a, has_precond, precond_ptr, b, mut x, norm_b, init_res,
				init_rel, mut dst)
		}
		.unset {
			errors.new_literal(err_invalid_policy, .invalid_input, 'unset linear solver method')
		}
	}
}

// solve_into solves `a * dst = b` without a preconditioner, checking `ctx` each iteration.
// Stages updates privately and commits `dst` ONLY when `status == .converged`; on any
// non-converged status (including `.max_iterations`, `.not_spd`, `.canceled`) or error,
// `dst` remains bit-for-bit unchanged. For `.cg`, `.not_spd` reports detected non-positive
// curvature `p^T A p <= 0` along explored Krylov directions (not full eigenvalue certification).
pub fn (s LinearSolver) solve_into(ctx &bctx.Context, a &sparse.Csr, b []f64, mut dst []f64) !SolveReport {
	return solve_linear_impl(s, ctx, a, false, unsafe { nil }, b, mut dst)
}

// solve_preconditioned_into solves `a * dst = b` using `precond`, checking `ctx` each iteration.
// Stages updates privately and commits `dst` ONLY when `status == .converged`.
pub fn (s LinearSolver) solve_preconditioned_into(ctx &bctx.Context, a &sparse.Csr, precond &sparse.Preconditioner, b []f64, mut dst []f64) !SolveReport {
	return solve_linear_impl(s, ctx, a, true, voidptr(precond), b, mut dst)
}

// solve_linear_into is a one-line convenience wrapper constructing a LinearSolver
// from cfg and solving `a * dst = b`.
pub fn solve_linear_into(ctx &bctx.Context, a &sparse.Csr, b []f64, mut dst []f64, cfg LinearSolveConfig) !SolveReport {
	solver := new_linear_solver(cfg)!
	return solver.solve_into(ctx, a, b, mut dst)
}
