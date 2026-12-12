module graph

import base.context as bctx
import base.errors
import memory

// Matching owns a maximum-cardinality bipartite matching computed via Hopcroft-Karp.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Matching {
mut:
	gid         u64
	n_nodes     int
	match_size  int
	partner_buf memory.Buffer[int]
	initialized bool
}

// is_valid reports whether m holds a live Matching result.
pub fn (m &Matching) is_valid() bool {
	return m.initialized && m.gid != 0 && m.n_nodes > 0
}

// size returns the number of matched edges (0 if uninitialized).
pub fn (m &Matching) size() int {
	return if m.is_valid() { m.match_size } else { 0 }
}

// partner_of returns `(partner, true)` if `node` is matched, or `(NodeId{}, false)` if unmatched.
// Fails closed on uninitialized m or invalid/cross-graph `node`.
pub fn (m &Matching) partner_of(node NodeId) !(NodeId, bool) {
	_ = node
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized matching')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_matched reports whether `node` has a matched partner in m.
pub fn (m &Matching) is_matched(node NodeId) !bool {
	_ = node
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized matching')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases owned matching storage idempotently.
pub fn (mut m Matching) destroy() {
	m.partner_buf.destroy()
	m = Matching{}
}

// bipartite_matching requires an `.undirected` CsrGraph (failing closed with
// `err_undirected_required` on directed graphs), verifies bipartiteness via 2-coloring
// (failing closed with `err_not_bipartite` on odd cycles or self-loops), and computes
// a maximum-cardinality matching via Hopcroft-Karp while checking cooperative `ctx`.
pub fn (g &CsrGraph) bipartite_matching(ctx &bctx.Context) !Matching {
	_ = ctx
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	if g.dir != .undirected {
		return errors.new_literal(err_undirected_required, .invalid_input, 'bipartite_matching requires an undirected graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
