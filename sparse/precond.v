module sparse

import base.errors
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
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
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
	_ = r
	_ = dst
	if alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized preconditioner')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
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
