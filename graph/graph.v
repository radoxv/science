// Module graph provides compressed sparse row graphs (`CsrGraph`) with
// graph-scoped `NodeId` handles, explicit directedness and weight policies,
// `Topology` snapshots, bounded `Frontier` (`collections.queue.Ring` +
// `collections.bitset.BitSet`), shortest-path algorithms (`Path`), Kahn
// topological sort, connected/SCC components, and Hopcroft-Karp bipartite matching.
module graph

import base.errors
import base.resources
import kernels
import math
import memory
import sync.stdatomic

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
pub const err_invalid_weight = 232021

struct GraphIdCounter {
mut:
	next u64 = 1
}

const graph_id_counter = GraphIdCounter{}

fn next_graph_id() !u64 {
	ptr := unsafe { &u64(&graph_id_counter.next) }
	for {
		cur := stdatomic.load_u64(ptr)
		if cur == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'graph id overflow')
		}
		if stdatomic.compare_and_swap_u64(ptr, cur, cur + 1) {
			return cur
		}
	}
	return 0
}

fn translate_mem_err(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	if code == memory.err_overflow {
		return errors.new_literal(err_overflow, .invalid_input, 'graph buffer size overflow')
	}
	if code == memory.err_limit_exceeded || code == resources.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph buffer budget exceeded')
	}
	return errors.new_literal(err_allocation_failed, .unavailable, 'graph buffer allocation failed')
}

fn alloc_buf[T](count int) !memory.Buffer[T] {
	return memory.buffer[T](count) or { return translate_mem_err(err) }
}

fn alloc_buf_with_budget[T](count int, mut budget resources.Budget) !memory.Buffer[T] {
	return memory.buffer_with_budget[T](count, mut budget) or { return translate_mem_err(err) }
}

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
	mut b := GraphBuilder{
		cfg:         cfg
		count:       0
		initialized: true
	}
	mut ok := false
	defer {
		if !ok {
			b.destroy()
		}
	}
	b.src_buf = alloc_buf[int](cfg.max_edges)!
	b.dst_buf = alloc_buf[int](cfg.max_edges)!
	b.w_buf = alloc_buf[f64](cfg.max_edges)!
	b.lbl_buf = alloc_buf[u32](cfg.max_edges)!
	ok = true
	return b
}

// new_graph_builder_with_budget constructs a GraphBuilder reserving backing storage from budget.
pub fn new_graph_builder_with_budget(cfg GraphBuilderConfig, mut budget resources.Budget) !GraphBuilder {
	cfg.validate()!
	mut b := GraphBuilder{
		cfg:         cfg
		count:       0
		initialized: true
	}
	mut ok := false
	defer {
		if !ok {
			b.destroy()
		}
	}
	b.src_buf = alloc_buf_with_budget[int](cfg.max_edges, mut budget)!
	b.dst_buf = alloc_buf_with_budget[int](cfg.max_edges, mut budget)!
	b.w_buf = alloc_buf_with_budget[f64](cfg.max_edges, mut budget)!
	b.lbl_buf = alloc_buf_with_budget[u32](cfg.max_edges, mut budget)!
	ok = true
	return b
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
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph builder')
	}
	if edge.src < 0 || edge.src >= b.cfg.node_count || edge.dst < 0
		|| edge.dst >= b.cfg.node_count {
		return errors.new_literal(err_invalid_edge, .invalid_input, 'edge endpoint out of bounds')
	}
	if edge.src == edge.dst && b.cfg.self_loop_policy == .reject {
		return errors.new_literal(err_self_loop_denied, .invalid_input, 'self-loop edge denied by policy')
	}
	if math.is_nan(edge.weight) || math.is_inf(edge.weight, 0) {
		if b.cfg.nan_policy == .reject {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite edge weight rejected')
		}
	}
	if edge.weight < 0.0 && b.cfg.weight_policy == .non_negative_only {
		return errors.new_literal(err_negative_weight, .invalid_input, 'negative edge weight denied by policy')
	}
	if b.count >= b.cfg.max_edges {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'graph builder edge capacity exceeded')
	}
	b.src_buf.set(b.count, edge.src)!
	b.dst_buf.set(b.count, edge.dst)!
	b.w_buf.set(b.count, edge.weight)!
	b.lbl_buf.set(b.count, edge.label)!
	b.count++
}

// clear removes all staged edges while retaining capacity.
pub fn (mut b GraphBuilder) clear() {
	if b.is_valid() {
		b.count = 0
	}
}

fn compare_edges(a &Edge, b &Edge) int {
	if a.src < b.src {
		return -1
	}
	if a.src > b.src {
		return 1
	}
	if a.dst < b.dst {
		return -1
	}
	if a.dst > b.dst {
		return 1
	}
	a_nan := math.is_nan(a.weight)
	b_nan := math.is_nan(b.weight)
	if a_nan != b_nan {
		return if a_nan { 1 } else { -1 }
	}
	if !a_nan {
		if a.weight < b.weight {
			return -1
		}
		if a.weight > b.weight {
			return 1
		}
	}
	if a.label < b.label {
		return -1
	}
	if a.label > b.label {
		return 1
	}
	return 0
}

fn checked_arc_cap(n_logical int, dir Directedness) !int {
	if dir == .undirected {
		cap := memory.checked_mul_u64(u64(n_logical), 2) or {
			errors.destroy_error(err)
			return errors.new_literal(err_overflow, .invalid_input, 'undirected arc count overflow')
		}
		if cap > u64(max_int) || !memory.check_array_metadata_cap(int(cap), u64(sizeof(Edge))) {
			return errors.new_literal(err_overflow, .invalid_input, 'arc count overflow')
		}
		return int(cap)
	}
	if !memory.check_array_metadata_cap(n_logical, u64(sizeof(Edge))) {
		return errors.new_literal(err_overflow, .invalid_input, 'arc count overflow')
	}
	return n_logical
}

fn alloc_csr_graph(gid u64, dir Directedness, n int, n_edges int, n_arcs int, has_neg bool, has_loops bool, has_non_finite bool, has_non_int bool, max_w f64) !CsrGraph {
	if n == max_int || !memory.check_array_metadata_cap(n + 1, u64(sizeof(int))) {
		return errors.new_literal(err_overflow, .invalid_input, 'graph node count overflow')
	}
	mut g := CsrGraph{
		gid:            gid
		ver:            1
		dir:            dir
		n_nodes:        n
		n_edges:        n_edges
		n_arcs:         n_arcs
		has_neg:        has_neg
		has_loops:      has_loops
		has_non_finite: has_non_finite
		has_non_int:    has_non_int
		max_w:          max_w
		has_arc_bufs:   n_arcs > 0
		initialized:    true
	}
	mut ok := false
	defer {
		if !ok {
			g.destroy()
		}
	}
	g.offsets = alloc_buf[int](n + 1)!
	if n_arcs > 0 {
		g.neighbors = alloc_buf[int](n_arcs)!
		g.weights = alloc_buf[f64](n_arcs)!
		g.labels = alloc_buf[u32](n_arcs)!
	}
	ok = true
	return g
}

fn zero_int_buf(buf memory.Buffer[int]) ! {
	mut b := buf
	b.fill(0)!
}

fn fill_csr_buffers(offsets_arg memory.Buffer[int], neighbors_arg memory.Buffer[int], weights_arg memory.Buffer[f64], labels_arg memory.Buffer[u32], n int, off_tmp []int, arcs []Edge) ! {
	mut offsets := offsets_arg
	mut neighbors := neighbors_arg
	mut weights := weights_arg
	mut labels := labels_arg
	for i := 0; i <= n; i++ {
		offsets.set(i, off_tmp[i])!
	}
	for idx, e in arcs {
		neighbors.set(idx, e.dst)!
		weights.set(idx, e.weight)!
		labels.set(idx, e.label)!
	}
}

// build normalizes staged edges into an immutable `CsrGraph` with a fresh monotonic
// `graph_id` (unique per build even from the same builder) without mutating b.
// Zero-edge graphs are valid and do not allocate arc buffers.
pub fn (b &GraphBuilder) build() !CsrGraph {
	if !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph builder')
	}
	n := b.cfg.node_count
	if n == max_int || !memory.check_array_metadata_cap(n + 1, u64(sizeof(int))) {
		return errors.new_literal(err_overflow, .invalid_input, 'graph node count overflow')
	}
	if b.count > 0 && !memory.check_array_metadata_cap(b.count, u64(sizeof(Edge))) {
		return errors.new_literal(err_overflow, .invalid_input, 'edge staging workspace overflow')
	}
	gid := next_graph_id()!
	if b.count == 0 {
		g := alloc_csr_graph(gid, b.cfg.directedness, n, 0, 0, false, false, false, false,
			0.0)!
		zero_int_buf(g.offsets)!
		return g
	}

	mut staged := []Edge{cap: b.count}
	defer {
		unsafe { staged.free() }
	}
	for i := 0; i < b.count; i++ {
		s := b.src_buf.at(i)!
		d := b.dst_buf.at(i)!
		w := b.w_buf.at(i)!
		lbl := b.lbl_buf.at(i)!
		if b.cfg.directedness == .undirected && s > d {
			staged << Edge{
				src:    d
				dst:    s
				weight: w
				label:  lbl
			}
		} else {
			staged << Edge{
				src:    s
				dst:    d
				weight: w
				label:  lbl
			}
		}
	}
	staged.sort_with_compare(compare_edges)

	mut logical := []Edge{cap: b.count}
	defer {
		unsafe { logical.free() }
	}
	for i := 0; i < staged.len; i++ {
		cur := staged[i]
		if logical.len > 0 {
			prev := logical[logical.len - 1]
			if prev.src == cur.src && prev.dst == cur.dst {
				if b.cfg.duplicate_policy == .reject {
					return errors.new_literal(err_duplicate_edge, .conflict, 'duplicate edge rejected by policy')
				}
				if b.cfg.duplicate_policy == .keep_min_weight {
					continue
				}
			}
		}
		logical << cur
	}

	arc_cap := checked_arc_cap(logical.len, b.cfg.directedness)!
	mut arcs := []Edge{cap: arc_cap}
	defer {
		unsafe { arcs.free() }
	}
	for e in logical {
		arcs << e
		if b.cfg.directedness == .undirected && e.src != e.dst {
			arcs << Edge{
				src:    e.dst
				dst:    e.src
				weight: e.weight
				label:  e.label
			}
		}
	}
	n_edges := logical.len
	arcs.sort_with_compare(compare_edges)

	n_arcs := arcs.len
	mut off_tmp := []int{len: n + 1, init: 0}
	defer {
		unsafe { off_tmp.free() }
	}
	mut has_neg := false
	mut has_loops := false
	mut has_non_finite := false
	mut has_non_int := false
	mut max_w := 0.0
	for e in arcs {
		if !math.is_finite(e.weight) {
			has_non_finite = true
		} else {
			if e.weight != math.trunc(e.weight) {
				has_non_int = true
			}
			if e.weight > max_w {
				max_w = e.weight
			}
		}
		if e.weight < 0.0 {
			has_neg = true
		}
		if e.src == e.dst {
			has_loops = true
		}
		off_tmp[e.src + 1]++
	}
	for i := 1; i <= n; i++ {
		off_tmp[i] += off_tmp[i - 1]
	}

	g := alloc_csr_graph(gid, b.cfg.directedness, n, n_edges, n_arcs, has_neg, has_loops,
		has_non_finite, has_non_int, max_w)!
	fill_csr_buffers(g.offsets, g.neighbors, g.weights, g.labels, n, off_tmp, arcs)!
	return g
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
	gid            u64
	ver            u64
	dir            Directedness
	n_nodes        int
	n_edges        int
	n_arcs         int
	has_neg        bool
	has_loops      bool
	has_non_finite bool
	has_non_int    bool
	max_w          f64
	offsets        memory.Buffer[int]
	neighbors      memory.Buffer[int]
	weights        memory.Buffer[f64]
	labels         memory.Buffer[u32]
	has_arc_bufs   bool
	initialized    bool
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

fn (g &CsrGraph) validate_node(node NodeId) !int {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	if !node.is_valid() {
		return errors.new_literal(err_invalid_node, .invalid_input, 'invalid node id')
	}
	if node.gid != g.gid {
		return errors.new_literal(err_cross_graph_node, .conflict, 'node id belongs to a different graph')
	}
	if node.idx >= g.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node index out of bounds')
	}
	return node.idx
}

// out_degree returns the number of outgoing adjacency entries for `node`.
pub fn (g &CsrGraph) out_degree(node NodeId) !int {
	idx := g.validate_node(node)!
	start := g.offsets.at(idx)!
	end := g.offsets.at(idx + 1)!
	return end - start
}

// copy_neighbors_into copies outgoing neighbor indices of `node` into `dst` (canonical
// `mut dst` first), returning the count written (error-atomic).
pub fn (g &CsrGraph) copy_neighbors_into(mut dst []int, node NodeId) !int {
	idx := g.validate_node(node)!
	start := g.offsets.at(idx)!
	end := g.offsets.at(idx + 1)!
	deg := end - start
	if dst.len < deg {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice too small for neighbors')
	}
	for i := 0; i < deg; i++ {
		dst[i] = g.neighbors.at(start + i)!
	}
	return deg
}

// has_edge reports whether an edge `(src -> dst)` exists in g.
pub fn (g &CsrGraph) has_edge(src NodeId, dst NodeId) !bool {
	u := g.validate_node(src)!
	v := g.validate_node(dst)!
	if !g.has_arc_bufs {
		return false
	}
	mut lo := g.offsets.at(u)!
	mut hi := g.offsets.at(u + 1)! - 1
	for lo <= hi {
		mid := lo + (hi - lo) / 2
		cand := g.neighbors.at(mid)!
		if cand == v {
			return true
		}
		if cand < v {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return false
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
