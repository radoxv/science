module sparse

import base.errors
import math
import memory

// Preconditioner owns an explicit algebraic preconditioner (Identity, Jacobi,
// SSOR, or zero-fill ILU(0)) constructed for a square Csr matrix.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Preconditioner {
mut:
	cfg         PreconditionerConfig
	n           int
	min_piv     f64
	inv_diag    memory.Buffer[f64]
	row_ptr     memory.Buffer[int]
	col_idx     memory.Buffer[int]
	diag_pos    memory.Buffer[int]
	lu_vals     memory.Buffer[f64]
	has_diag    bool
	has_factors bool
	initialized bool
}

// new_preconditioner builds a validated Preconditioner for square Csr matrix a.
// Fails closed with `err_singular_pivot` if any required pivot is missing or satisfies `|d| <= cfg.pivot_tol`.
pub fn new_preconditioner(a &Csr, cfg PreconditionerConfig) !Preconditioner {
	cfg.validate()!
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized csr matrix')
	}
	if a.n_rows != a.n_cols {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'preconditioner requires a square csr matrix')
	}
	n := a.n_rows
	if cfg.kind == .identity {
		return Preconditioner{
			cfg:         cfg
			n:           n
			min_piv:     1.0
			has_diag:    false
			has_factors: false
			initialized: true
		}
	}
	if !a.has_entries || a.n_nnz == 0 {
		return errors.new_literal(err_singular_pivot, .invalid_input, 'missing diagonal entry in empty matrix')
	}
	if cfg.kind == .jacobi {
		mut inv_d := alloc_buf[f64](n)!
		mut ok := false
		defer {
			if !ok {
				inv_d.destroy()
			}
		}
		mut min_piv := 0.0
		for i := 0; i < n; i++ {
			start := a.row_ptr.at(i)!
			end := a.row_ptr.at(i + 1)!
			pos := find_sorted_int(&a.col_idx, start, end, i)!
			if pos < 0 {
				return errors.new_literal(err_singular_pivot, .invalid_input, 'missing diagonal entry for jacobi preconditioner')
			}
			d := a.values.at(pos)!
			if cfg.nan_policy == .reject && !math.is_finite(d) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite diagonal entry under reject policy')
			}
			ad := math.abs(d)
			if ad <= cfg.pivot_tol || math.is_nan(ad) {
				return errors.new_literal(err_singular_pivot, .invalid_input, 'singular diagonal pivot in jacobi preconditioner')
			}
			if i == 0 || ad < min_piv {
				min_piv = ad
			}
			inv := 1.0 / d
			if cfg.nan_policy == .reject && !math.is_finite(inv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite inverse diagonal under reject policy')
			}
			inv_d.set(i, inv)!
		}
		ok = true
		return Preconditioner{
			cfg:         cfg
			n:           n
			min_piv:     min_piv
			inv_diag:    inv_d
			has_diag:    true
			has_factors: false
			initialized: true
		}
	}

	// Both .ssor and .ilu0 copy the CSR sparsity pattern and track diagonal positions.
	mut rp := alloc_buf[int](n + 1)!
	mut ok := false
	defer {
		if !ok {
			rp.destroy()
		}
	}
	mut dp := alloc_buf[int](n)!
	defer {
		if !ok {
			dp.destroy()
		}
	}
	mut ci := alloc_buf[int](a.n_nnz)!
	defer {
		if !ok {
			ci.destroy()
		}
	}
	mut lu := alloc_buf[f64](a.n_nnz)!
	defer {
		if !ok {
			lu.destroy()
		}
	}
	for i := 0; i <= n; i++ {
		rp.set(i, a.row_ptr.at(i)!)!
	}
	for k := 0; k < a.n_nnz; k++ {
		v := a.values.at(k)!
		if cfg.nan_policy == .reject && !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matrix entry under reject policy')
		}
		ci.set(k, a.col_idx.at(k)!)!
		lu.set(k, v)!
	}
	mut min_piv := 0.0
	for i := 0; i < n; i++ {
		start := rp.at(i)!
		end := rp.at(i + 1)!
		pos := find_sorted_int(&ci, start, end, i)!
		if pos < 0 {
			return errors.new_literal(err_singular_pivot, .invalid_input, 'missing diagonal entry in preconditioner')
		}
		dp.set(i, pos)!
		d := lu.at(pos)!
		ad := math.abs(d)
		if ad <= cfg.pivot_tol || math.is_nan(ad) {
			return errors.new_literal(err_singular_pivot, .invalid_input, 'singular diagonal pivot in preconditioner')
		}
		if i == 0 || ad < min_piv {
			min_piv = ad
		}
	}

	if cfg.kind == .ilu0 {
		for i := 0; i < n; i++ {
			row_start := rp.at(i)!
			row_end := rp.at(i + 1)!
			d_pos := dp.at(i)!
			for k_pos := row_start; k_pos < d_pos; k_pos++ {
				k := ci.at(k_pos)!
				u_kk := lu.at(dp.at(k)!)!
				ak := math.abs(u_kk)
				if ak <= cfg.pivot_tol || math.is_nan(ak) {
					return errors.new_literal(err_singular_pivot, .invalid_input, 'singular ilu0 pivot')
				}
				lik := lu.at(k_pos)! / u_kk
				if cfg.nan_policy == .reject && !math.is_finite(lik) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ilu0 multiplier under reject policy')
				}
				lu.set(k_pos, lik)!
				mut p_i := k_pos + 1
				mut p_k := dp.at(k)! + 1
				k_row_end := rp.at(k + 1)!
				for p_i < row_end && p_k < k_row_end {
					col_i := ci.at(p_i)!
					col_k := ci.at(p_k)!
					if col_i == col_k {
						upd := lu.at(p_i)! - lik * lu.at(p_k)!
						if cfg.nan_policy == .reject && !math.is_finite(upd) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ilu0 update under reject policy')
						}
						lu.set(p_i, upd)!
						p_i++
						p_k++
					} else if col_i < col_k {
						p_i++
					} else {
						p_k++
					}
				}
			}
			u_ii := lu.at(d_pos)!
			if cfg.nan_policy == .reject && !math.is_finite(u_ii) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ilu0 diagonal under reject policy')
			}
			ai := math.abs(u_ii)
			if ai <= cfg.pivot_tol || math.is_nan(ai) {
				return errors.new_literal(err_singular_pivot, .invalid_input, 'singular ilu0 diagonal pivot')
			}
			if i == 0 || ai < min_piv {
				min_piv = ai
			}
		}
	}

	ok = true
	return Preconditioner{
		cfg:         cfg
		n:           n
		min_piv:     min_piv
		row_ptr:     rp
		col_idx:     ci
		diag_pos:    dp
		lu_vals:     lu
		has_diag:    false
		has_factors: true
		initialized: true
	}
}

// is_valid reports whether p holds a live initialized Preconditioner.
pub fn (p &Preconditioner) is_valid() bool {
	return p.initialized && p.n > 0 && p.cfg.kind != .unset
}

// kind returns the configured PreconditionerKind (`.unset` if uninitialized).
pub fn (p &Preconditioner) kind() PreconditionerKind {
	return if p.is_valid() { p.cfg.kind } else { .unset }
}

// dim returns the matrix dimension `n` of p (0 if uninitialized).
pub fn (p &Preconditioner) dim() int {
	return if p.is_valid() { p.n } else { 0 }
}

// min_pivot returns the smallest absolute diagonal pivot observed during construction (0.0 if uninitialized).
pub fn (p &Preconditioner) min_pivot() f64 {
	return if p.is_valid() { p.min_piv } else { 0.0 }
}

// apply_into solves `M * dst = r` error-atomically under explicit alias_policy.
pub fn (p &Preconditioner) apply_into(r []f64, mut dst []f64, alias_policy memory.AliasPolicy) ! {
	if alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized preconditioner')
	}
	if r.len != p.n || dst.len != p.n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'preconditioner vector length mismatch')
	}
	check_slice_overlap_f64(r, dst, alias_policy)!
	validate_finite_slice(r, p.cfg.nan_policy)!
	if p.cfg.kind == .identity {
		unsafe { vmemmove(dst.data, r.data, p.n * int(sizeof(f64))) }
		return
	}
	if p.cfg.kind == .jacobi {
		if p.cfg.nan_policy == .reject {
			for i in 0 .. p.n {
				if !math.is_finite(r[i] * p.inv_diag.at(i)!) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
				}
			}
		}
		if f64_slices_overlap(r, dst) {
			unsafe { vmemmove(dst.data, r.data, p.n * int(sizeof(f64))) }
			for i in 0 .. p.n {
				dst[i] *= p.inv_diag.at(i)!
			}
		} else {
			for i in 0 .. p.n {
				dst[i] = r[i] * p.inv_diag.at(i)!
			}
		}
		return
	}
	staged := p.cfg.nan_policy == .reject || (r.data != dst.data && f64_slices_overlap(r, dst))
	// vlint:allow(mem-into-direct-alloc): Triangular solves reuse prior outputs and can overflow mid-solve or clobber future RHS entries with shifted overlap.
	mut tmp := if staged { []f64{len: p.n} } else { borrow_f64_dst(dst) }
	defer {
		if staged {
			unsafe { tmp.free() }
		}
	}
	match p.cfg.kind {
		.ssor {
			for i := 0; i < p.n; i++ {
				d_pos := p.diag_pos.at(i)!
				d_i := p.lu_vals.at(d_pos)!
				mut sum := 0.0
				for k := p.row_ptr.at(i)!; k < d_pos; k++ {
					sum += p.lu_vals.at(k)! * tmp[p.col_idx.at(k)!]
				}
				tmp[i] = (p.cfg.omega / d_i) * (r[i] - sum)
			}
			scale := 2.0 - p.cfg.omega
			for i := p.n - 1; i >= 0; i-- {
				d_pos := p.diag_pos.at(i)!
				d_i := p.lu_vals.at(d_pos)!
				row_end := p.row_ptr.at(i + 1)!
				mut sum := 0.0
				for k := d_pos + 1; k < row_end; k++ {
					sum += p.lu_vals.at(k)! * tmp[p.col_idx.at(k)!]
				}
				tmp[i] = scale * tmp[i] - (p.cfg.omega / d_i) * sum
			}
		}
		.ilu0 {
			for i := 0; i < p.n; i++ {
				d_pos := p.diag_pos.at(i)!
				mut sum := 0.0
				for k := p.row_ptr.at(i)!; k < d_pos; k++ {
					sum += p.lu_vals.at(k)! * tmp[p.col_idx.at(k)!]
				}
				tmp[i] = r[i] - sum
			}
			for i := p.n - 1; i >= 0; i-- {
				d_pos := p.diag_pos.at(i)!
				row_end := p.row_ptr.at(i + 1)!
				mut sum := 0.0
				for k := d_pos + 1; k < row_end; k++ {
					sum += p.lu_vals.at(k)! * tmp[p.col_idx.at(k)!]
				}
				tmp[i] = (tmp[i] - sum) / p.lu_vals.at(d_pos)!
			}
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset preconditioner kind')
		}
	}
	if staged {
		validate_finite_slice(tmp, p.cfg.nan_policy)!
		for i := 0; i < p.n; i++ {
			dst[i] = tmp[i]
		}
	}
}

// destroy releases all buffers owned by p idempotently.
pub fn (mut p Preconditioner) destroy() {
	if p.has_diag {
		p.inv_diag.destroy()
	}
	if p.has_factors {
		p.row_ptr.destroy()
		p.col_idx.destroy()
		p.diag_pos.destroy()
		p.lu_vals.destroy()
	}
	p = Preconditioner{}
}
