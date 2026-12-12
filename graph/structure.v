module graph

import base.context as bctx
import base.errors
import memory

// ComponentKind selects connected-component semantics. Zero value `.unset` fails closed.
pub enum ComponentKind {
	unset
	connected
	weakly_connected
	strongly_connected
}

// Topology is an immutable value snapshot summarizing a CsrGraph's identity,
// structural version, directedness, acyclicity, connectivity, and edge attributes.
// Pure value type (0 heap allocations).
pub struct Topology {
	gid         u64
	ver         u64
	dir         Directedness
	n_nodes     int
	n_edges     int
	dag         bool
	comp_count  int
	neg_weights bool
	self_loops  bool
	initialized bool
}

// is_valid reports whether t was produced by `CsrGraph.analyze_topology`.
pub fn (t Topology) is_valid() bool {
	return t.initialized && t.gid != 0 && t.dir != .unset
}

// graph_id returns the source graph identifier (0 if uninitialized).
pub fn (t Topology) graph_id() u64 {
	return if t.is_valid() { t.gid } else { 0 }
}

// version returns the source graph version (0 if uninitialized).
pub fn (t Topology) version() u64 {
	return if t.is_valid() { t.ver } else { 0 }
}

// directedness returns the source graph directedness.
pub fn (t Topology) directedness() Directedness {
	return if t.is_valid() { t.dir } else { .unset }
}

// node_count returns the vertex count recorded in t.
pub fn (t Topology) node_count() int {
	return if t.is_valid() { t.n_nodes } else { 0 }
}

// edge_count returns the logical edge count recorded in t.
pub fn (t Topology) edge_count() int {
	return if t.is_valid() { t.n_edges } else { 0 }
}

// is_dag reports whether the graph is directed and acyclic.
pub fn (t Topology) is_dag() bool {
	return t.is_valid() && t.dag
}

// component_count returns connected components (undirected) or weakly connected components (directed).
pub fn (t Topology) component_count() int {
	return if t.is_valid() { t.comp_count } else { 0 }
}

// has_negative_weights reports whether any negative edge weight is present.
pub fn (t Topology) has_negative_weights() bool {
	return t.is_valid() && t.neg_weights
}

// has_self_loops reports whether any `(u, u)` edge is present.
pub fn (t Topology) has_self_loops() bool {
	return t.is_valid() && t.self_loops
}

// TopoOrder owns a deterministic topological vertex ordering of a directed acyclic CsrGraph.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct TopoOrder {
mut:
	gid         u64
	n_nodes     int
	order_buf   memory.Buffer[int]
	initialized bool
}

// is_valid reports whether o holds a live TopoOrder.
pub fn (o &TopoOrder) is_valid() bool {
	return o.initialized && o.gid != 0 && o.n_nodes > 0
}

// len returns the number of vertices in o (0 if uninitialized).
pub fn (o &TopoOrder) len() int {
	return if o.is_valid() { o.n_nodes } else { 0 }
}

// node_at returns the graph-scoped NodeId at position `index` in topological order.
pub fn (o &TopoOrder) node_at(index int) !NodeId {
	_ = index
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized topological order')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// copy_order_into copies all vertex indices in topological order into `dst` (error-atomic).
pub fn (o &TopoOrder) copy_order_into(mut dst []int) !int {
	_ = dst
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized topological order')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases owned ordering storage idempotently.
pub fn (mut o TopoOrder) destroy() {
	o.order_buf.destroy()
	o = TopoOrder{}
}

// Components owns a vertex-to-component partition of a CsrGraph.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Components {
mut:
	gid         u64
	kind        ComponentKind
	n_nodes     int
	n_comps     int
	comp_buf    memory.Buffer[int]
	initialized bool
}

// is_valid reports whether c holds a live Components result.
pub fn (c &Components) is_valid() bool {
	return c.initialized && c.gid != 0 && c.n_nodes > 0 && c.kind != .unset
}

// component_count returns the total number of distinct components (0 if uninitialized).
pub fn (c &Components) component_count() int {
	return if c.is_valid() { c.n_comps } else { 0 }
}

// component_of returns the 0-based component ID for graph-scoped `node`.
pub fn (c &Components) component_of(node NodeId) !int {
	_ = node
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized components')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// same_component reports whether `a` and `b` belong to the same component in the same graph.
pub fn (c &Components) same_component(a NodeId, b NodeId) !bool {
	ca := c.component_of(a)!
	cb := c.component_of(b)!
	return ca == cb
}

// destroy releases owned component buffers idempotently.
pub fn (mut c Components) destroy() {
	c.comp_buf.destroy()
	c = Components{}
}

// analyze_topology computes a structural Topology snapshot of g, checking `ctx`.
pub fn (g &CsrGraph) analyze_topology(ctx &bctx.Context) !Topology {
	_ = ctx
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// topological_sort returns a deterministic Kahn topological ordering of a directed acyclic graph.
// Fails closed with `err_directed_required` on undirected graphs and `err_cycle_detected` on cycles.
pub fn (g &CsrGraph) topological_sort(ctx &bctx.Context) !TopoOrder {
	_ = ctx
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// components computes connected, weakly connected, or Tarjan strongly connected components.
pub fn (g &CsrGraph) components(ctx &bctx.Context, kind ComponentKind) !Components {
	_ = ctx
	if kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset component kind')
	}
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// bfs_distances_into runs BFS from `source` using caller-owned bounded `frontier`,
// writing hop distances (`-1` if unreachable) into `dst` (error-atomic on invalid
// inputs or frontier capacity overflow; clears `frontier` before returning on overflow).
pub fn (g &CsrGraph) bfs_distances_into(ctx &bctx.Context, source NodeId, mut frontier Frontier, mut dst []int) !int {
	_ = ctx
	_ = source
	_ = frontier
	_ = dst
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
