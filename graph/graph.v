// Module graph provides compressed sparse row graphs (`CsrGraph`) with
// graph-scoped `NodeId` handles, explicit directedness and weight policies,
// `Topology` snapshots, bounded `Frontier` (`collections.queue.Ring` +
// `collections.bitset.BitSet`), shortest-path algorithms (`Path`), Kahn
// topological sort, connected/SCC components, and Hopcroft-Karp bipartite matching.
module graph

import base.errors
import base.resources
import kernels
import memory

// Stable local error codes for module science.graph (232000..232499).
pub const err_invalid_policy = 232001
pub const err_uninitialized = 232002
pub const err_invalid_node = 232003
pub const err_cross_graph_node = 232004
pub const err_invalid_edge = 232005
pub const err_duplicate_edge = 232006
pub const err_self_loop_denied = 232007
pub const err_negative_weight = 232008
pub const err_negative_cycle = 232009
pub const err_cycle_detected = 232010
pub const err_directed_required = 232011
pub const err_not_bipartite = 232012
pub const err_unreachable = 232013
pub const err_limit_exceeded = 232014
pub const err_overflow = 232015
pub const err_canceled = 232016
pub const err_deadline_exceeded = 232017
pub const err_nan_or_inf = 232018
pub const err_allocation_failed = 232019
pub const err_undirected_required = 232020

const err_stub_not_impl = 230499

// Directedness selects directed or undirected graph edge orientation.
// Zero value `.unset` fails closed.
pub enum Directedness {
	unset
	directed
	undirected
}

// DuplicateEdgePolicy controls how repeated `(src, dst)` edges are handled during build.
// Zero value `.unset` fails closed.
pub enum DuplicateEdgePolicy {
	unset
	reject
	keep_min_weight
	allow_parallel
}

// SelfLoopPolicy controls whether `(u, u)` edges are permitted during build.
// Zero value `.unset` fails closed.
pub enum SelfLoopPolicy {
	unset
	reject
	allow
}

// WeightPolicy controls whether negative finite edge weights are accepted during build.
// Zero value `.unset` fails closed.
pub enum WeightPolicy {
	unset
	non_negative_only
	allow_negative
}

// NodeId is an opaque stack handle identifying a vertex scoped to a specific `CsrGraph`.
// Zero value `NodeId{}` is invalid (`is_valid() == false`). Passing a NodeId to a
// different CsrGraph fails closed with `err_cross_graph_node`.
pub struct NodeId {
	gid   u64
	idx   int
	valid bool
}

// is_valid reports whether n is a validly created NodeId.
pub fn (n NodeId) is_valid() bool {
	return n.valid && n.gid != 0 && n.idx >= 0
}

// index returns the 0-based vertex index (`-1` if invalid).
pub fn (n NodeId) index() int {
	return if n.is_valid() { n.idx } else { -1 }
}

// graph_id returns the owning CsrGraph identifier (`0` if invalid).
pub fn (n NodeId) graph_id() u64 {
	return if n.is_valid() { n.gid } else { 0 }
}

// equals reports whether n and other refer to the same vertex in the same graph.
pub fn (n NodeId) equals(other NodeId) bool {
	return n.is_valid() && other.is_valid() && n.gid == other.gid && n.idx == other.idx
}

// Edge describes a weighted oriented edge `(src -> dst)` with optional user label.
pub struct Edge {
pub:
	src    int
	dst    int
	weight f64
	label  u32
}

// GraphBuilderConfig configures vertex count, edge capacity, directedness, and
// edge normalization policies. Zero value fails closed.
pub struct GraphBuilderConfig {
pub:
	node_count       int
	max_edges        int
	directedness     Directedness
	duplicate_policy DuplicateEdgePolicy
	self_loop_policy SelfLoopPolicy
	weight_policy    WeightPolicy
	nan_policy       kernels.NanPolicy
}

// validate verifies that node/edge limits and all policy enums in c are valid.
pub fn (c GraphBuilderConfig) validate() ! {
	if c.node_count <= 0 || c.max_edges <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'node_count and max_edges must be positive')
	}
	if c.directedness == .unset || c.duplicate_policy == .unset || c.self_loop_policy == .unset
		|| c.weight_policy == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in GraphBuilderConfig')
	}
}

// strict_directed_builder_config returns a validated preset for simple directed
// non-negative weighted graphs (rejects duplicates, self-loops, negative weights, NaN).
pub fn strict_directed_builder_config(node_count int, max_edges int) !GraphBuilderConfig {
	cfg := GraphBuilderConfig{
		node_count:       node_count
		max_edges:        max_edges
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	cfg.validate()!
	return cfg
}

// strict_undirected_builder_config returns a validated preset for simple undirected
// non-negative weighted graphs.
pub fn strict_undirected_builder_config(node_count int, max_edges int) !GraphBuilderConfig {
	cfg := GraphBuilderConfig{
		node_count:       node_count
		max_edges:        max_edges
		directedness:     .undirected
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	cfg.validate()!
	return cfg
}

// GraphBuilder stages bounded edges error-atomically and builds an immutable `CsrGraph`.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct GraphBuilder {
mut:
	cfg         GraphBuilderConfig
	count       int
	src_buf     memory.Buffer[int]
	dst_buf     memory.Buffer[int]
	w_buf       memory.Buffer[f64]
	lbl_buf     memory.Buffer[u32]
	initialized bool
}

// new_graph_builder constructs a bounded GraphBuilder from validated cfg.
pub fn new_graph_builder(cfg GraphBuilderConfig) !GraphBuilder {
	cfg.validate()!
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// new_graph_builder_with_budget constructs a GraphBuilder reserving backing storage from budget.
pub fn new_graph_builder_with_budget(cfg GraphBuilderConfig, mut budget resources.Budget) !GraphBuilder {
	cfg.validate()!
	_ = budget
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether b holds an initialized GraphBuilder.
pub fn (b &GraphBuilder) is_valid() bool {
	return b.initialized && b.cfg.node_count > 0 && b.cfg.max_edges > 0
}

// edge_count returns the number of staged logical edges (0 if uninitialized).
pub fn (b &GraphBuilder) edge_count() int {
	return if b.is_valid() { b.count } else { 0 }
}

// add_edge appends a validated edge `(src, dst, weight)` with label 0 atomically.
pub fn (mut b GraphBuilder) add_edge(src int, dst int, weight f64) ! {
	return b.add_labeled_edge(Edge{
		src:    src
		dst:    dst
		weight: weight
		label:  0
	})
}

// add_labeled_edge appends a validated Edge atomically.
pub fn (mut b GraphBuilder) add_labeled_edge(edge Edge) ! {
	_ = edge
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph builder')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// clear removes all staged edges while retaining capacity.
pub fn (mut b GraphBuilder) clear() {
	if b.is_valid() {
		b.count = 0
	}
}

// build normalizes staged edges into an immutable `CsrGraph` with a fresh monotonic
// `graph_id` (unique per build even from the same builder) without mutating b.
// Zero-edge graphs are valid and do not allocate arc buffers.
pub fn (b &GraphBuilder) build() !CsrGraph {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph builder')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases all buffers owned by b idempotently.
pub fn (mut b GraphBuilder) destroy() {
	b.src_buf.destroy()
	b.dst_buf.destroy()
	b.w_buf.destroy()
	b.lbl_buf.destroy()
	b = GraphBuilder{}
}

// CsrGraph is an immutable Compressed Sparse Row graph with a unique `graph_id`
// and monotonic `version` for `NodeId` and `Topology` validation.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct CsrGraph {
mut:
	gid          u64
	ver          u64
	dir          Directedness
	n_nodes      int
	n_edges      int
	n_arcs       int
	has_neg      bool
	has_loops    bool
	offsets      memory.Buffer[int]
	neighbors    memory.Buffer[int]
	weights      memory.Buffer[f64]
	labels       memory.Buffer[u32]
	has_arc_bufs bool
	initialized  bool
}

// is_valid reports whether g holds a live initialized CsrGraph.
pub fn (g &CsrGraph) is_valid() bool {
	return g.initialized && g.gid != 0 && g.n_nodes > 0 && g.dir != .unset
}

// id returns the unique graph identifier (0 if uninitialized).
pub fn (g &CsrGraph) id() u64 {
	return if g.is_valid() { g.gid } else { 0 }
}

// version returns the graph structural version (0 if uninitialized).
pub fn (g &CsrGraph) version() u64 {
	return if g.is_valid() { g.ver } else { 0 }
}

// directedness returns `.directed` or `.undirected` (`.unset` if uninitialized).
pub fn (g &CsrGraph) directedness() Directedness {
	return if g.is_valid() { g.dir } else { .unset }
}

// node_count returns the number of vertices in g (0 if uninitialized).
pub fn (g &CsrGraph) node_count() int {
	return if g.is_valid() { g.n_nodes } else { 0 }
}

// edge_count returns the number of logical edges in g (0 if uninitialized).
pub fn (g &CsrGraph) edge_count() int {
	return if g.is_valid() { g.n_edges } else { 0 }
}

// has_negative_weights reports whether g stores any strictly negative edge weight.
pub fn (g &CsrGraph) has_negative_weights() bool {
	return g.is_valid() && g.has_neg
}

// node returns a graph-scoped NodeId for `index` in `[0, node_count)`.
pub fn (g &CsrGraph) node(index int) !NodeId {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	if index < 0 || index >= g.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node index out of bounds')
	}
	return NodeId{
		gid:   g.gid
		idx:   index
		valid: true
	}
}

// out_degree returns the number of outgoing adjacency entries for `node`.
pub fn (g &CsrGraph) out_degree(node NodeId) !int {
	_ = node
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// copy_neighbors_into copies outgoing neighbor indices of `node` into `dst` (canonical
// `mut dst` first), returning the count written (error-atomic).
pub fn (g &CsrGraph) copy_neighbors_into(mut dst []int, node NodeId) !int {
	_ = dst
	_ = node
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// has_edge reports whether an edge `(src -> dst)` exists in g.
pub fn (g &CsrGraph) has_edge(src NodeId, dst NodeId) !bool {
	_ = src
	_ = dst
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases all buffers owned by g idempotently.
pub fn (mut g CsrGraph) destroy() {
	g.offsets.destroy()
	if g.has_arc_bufs {
		g.neighbors.destroy()
		g.weights.destroy()
		g.labels.destroy()
	}
	g = CsrGraph{}
}
