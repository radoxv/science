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
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized topological order')
	}
	if index < 0 || index >= o.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'topological order index out of bounds')
	}
	idx := o.order_buf.at(index)!
	return NodeId{
		gid:   o.gid
		idx:   idx
		valid: true
	}
}

// copy_order_into copies all vertex indices in topological order into `dst` (error-atomic).
pub fn (o &TopoOrder) copy_order_into(mut dst []int) !int {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized topological order')
	}
	if dst.len < o.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice too small for topological order')
	}
	for i := 0; i < o.n_nodes; i++ {
		dst[i] = o.order_buf.at(i)!
	}
	return o.n_nodes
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
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized components')
	}
	if !node.is_valid() {
		return errors.new_literal(err_invalid_node, .invalid_input, 'invalid node id')
	}
	if node.gid != c.gid {
		return errors.new_literal(err_cross_graph_node, .conflict, 'node id belongs to a different graph')
	}
	if node.idx >= c.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node index out of bounds')
	}
	return c.comp_buf.at(node.idx)!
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

fn int_heap_push(mut heap []int, val int) {
	heap << val
	mut i := heap.len - 1
	for i > 0 {
		p := (i - 1) / 2
		if heap[p] <= heap[i] {
			break
		}
		tmp := heap[p]
		heap[p] = heap[i]
		heap[i] = tmp
		i = p
	}
}

fn int_heap_pop(mut heap []int) int {
	top := heap[0]
	last := heap[heap.len - 1]
	heap.delete_last()
	if heap.len > 0 {
		heap[0] = last
		mut i := 0
		for {
			left := 2 * i + 1
			if left >= heap.len {
				break
			}
			right := left + 1
			mut smallest := left
			if right < heap.len && heap[right] < heap[left] {
				smallest = right
			}
			if heap[i] <= heap[smallest] {
				break
			}
			tmp := heap[i]
			heap[i] = heap[smallest]
			heap[smallest] = tmp
			i = smallest
		}
	}
	return top
}

fn kahn_order(g &CsrGraph, ctx &bctx.Context) ![]int {
	if g.dir != .directed {
		return errors.new_literal(err_directed_required, .invalid_input, 'topological sort requires a directed graph')
	}
	check_ctx(ctx)!
	n := g.n_nodes
	mut indeg := []int{len: n, init: 0}
	mut heap := []int{cap: n}
	mut order := []int{cap: n}
	if g.has_arc_bufs {
		for e := 0; e < g.n_arcs; e++ {
			v := g.neighbors.at(e) or {
				unsafe {
					indeg.free()
					heap.free()
					order.free()
				}
				return err
			}
			indeg[v]++
		}
	}
	for i := 0; i < n; i++ {
		if indeg[i] == 0 {
			int_heap_push(mut heap, i)
		}
	}
	for heap.len > 0 {
		check_ctx(ctx) or {
			unsafe {
				indeg.free()
				heap.free()
				order.free()
			}
			return err
		}
		u := int_heap_pop(mut heap)
		order << u
		if g.has_arc_bufs {
			start := g.offsets.at(u) or {
				unsafe {
					indeg.free()
					heap.free()
					order.free()
				}
				return err
			}
			end := g.offsets.at(u + 1) or {
				unsafe {
					indeg.free()
					heap.free()
					order.free()
				}
				return err
			}
			for e := start; e < end; e++ {
				v := g.neighbors.at(e) or {
					unsafe {
						indeg.free()
						heap.free()
						order.free()
					}
					return err
				}
				indeg[v]--
				if indeg[v] == 0 {
					int_heap_push(mut heap, v)
				}
			}
		}
	}
	unsafe {
		indeg.free()
		heap.free()
	}
	if order.len != n {
		unsafe { order.free() }
		return errors.new_literal(err_cycle_detected, .conflict, 'cycle detected in directed graph')
	}
	return order
}

fn dsu_find(mut parent []int, x int) int {
	mut root := x
	for parent[root] != root {
		root = parent[root]
	}
	mut cur := x
	for cur != root {
		nxt := parent[cur]
		parent[cur] = root
		cur = nxt
	}
	return root
}

fn dsu_union(mut parent []int, mut rank []int, a int, b int) {
	mut ra := dsu_find(mut parent, a)
	mut rb := dsu_find(mut parent, b)
	if ra == rb {
		return
	}
	if rank[ra] < rank[rb] {
		tmp := ra
		ra = rb
		rb = tmp
	}
	parent[rb] = ra
	if rank[ra] == rank[rb] {
		rank[ra]++
	}
}

fn count_weak_components(g &CsrGraph, ctx &bctx.Context) !int {
	n := g.n_nodes
	mut parent := []int{len: n, init: index}
	mut rank := []int{len: n, init: 0}
	if g.has_arc_bufs {
		for u := 0; u < n; u++ {
			if (u & 255) == 0 {
				check_ctx(ctx) or {
					unsafe {
						parent.free()
						rank.free()
					}
					return err
				}
			}
			start := g.offsets.at(u) or {
				unsafe {
					parent.free()
					rank.free()
				}
				return err
			}
			end := g.offsets.at(u + 1) or {
				unsafe {
					parent.free()
					rank.free()
				}
				return err
			}
			for e := start; e < end; e++ {
				v := g.neighbors.at(e) or {
					unsafe {
						parent.free()
						rank.free()
					}
					return err
				}
				dsu_union(mut parent, mut rank, u, v)
			}
		}
	}
	mut count := 0
	for i := 0; i < n; i++ {
		if parent[i] == i {
			count++
		}
	}
	unsafe {
		parent.free()
		rank.free()
	}
	return count
}

// analyze_topology computes a structural Topology snapshot of g, checking `ctx`.
pub fn (g &CsrGraph) analyze_topology(ctx &bctx.Context) !Topology {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	check_ctx(ctx)!
	mut is_dag := false
	if g.dir == .directed {
		if order := kahn_order(g, ctx) {
			is_dag = true
			unsafe { order.free() }
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == err_canceled {
				return errors.new_literal(err_canceled, .canceled, 'context canceled')
			}
			if code == err_deadline_exceeded {
				return errors.new_literal(err_deadline_exceeded, .timeout, 'context deadline exceeded')
			}
			is_dag = false
		}
	}
	comp_count := count_weak_components(g, ctx)!
	return Topology{
		gid:         g.gid
		ver:         g.ver
		dir:         g.dir
		n_nodes:     g.n_nodes
		n_edges:     g.n_edges
		dag:         is_dag
		comp_count:  comp_count
		neg_weights: g.has_neg
		self_loops:  g.has_loops
		initialized: true
	}
}

// topological_sort returns a deterministic Kahn topological ordering of a directed acyclic graph.
// Fails closed with `err_directed_required` on undirected graphs and `err_cycle_detected` on cycles.
pub fn (g &CsrGraph) topological_sort(ctx &bctx.Context) !TopoOrder {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	order := kahn_order(g, ctx)!
	mut order_buf := memory.buffer[int](g.n_nodes) or {
		unsafe { order.free() }
		return translate_mem_err(err)
	}
	for i := 0; i < g.n_nodes; i++ {
		order_buf.set(i, order[i]) or {
			order_buf.destroy()
			unsafe { order.free() }
			return err
		}
	}
	unsafe { order.free() }
	return TopoOrder{
		gid:         g.gid
		n_nodes:     g.n_nodes
		order_buf:   order_buf
		initialized: true
	}
}

struct TarjanFrame {
mut:
	u        int
	edge_idx int
	end_idx  int
}

// components computes connected, weakly connected, or Tarjan strongly connected components.
pub fn (g &CsrGraph) components(ctx &bctx.Context, kind ComponentKind) !Components {
	if kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset component kind')
	}
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	check_ctx(ctx)!
	n := g.n_nodes
	mut comp_buf := memory.buffer[int](n) or { return translate_mem_err(err) }

	match kind {
		.connected {
			if g.dir != .undirected {
				comp_buf.destroy()
				return errors.new_literal(err_undirected_required, .invalid_input, 'connected components require an undirected graph')
			}
			mut comp_id := []int{len: n, init: -1}
			mut queue := []int{cap: n}
			mut n_comps := 0
			for start := 0; start < n; start++ {
				if comp_id[start] != -1 {
					continue
				}
				check_ctx(ctx) or {
					comp_buf.destroy()
					unsafe {
						comp_id.free()
						queue.free()
					}
					return err
				}
				cid := n_comps
				n_comps++
				comp_id[start] = cid
				queue.clear()
				queue << start
				mut head := 0
				for head < queue.len {
					u := queue[head]
					head++
					if g.has_arc_bufs {
						s := g.offsets.at(u) or {
							comp_buf.destroy()
							unsafe {
								comp_id.free()
								queue.free()
							}
							return err
						}
						e := g.offsets.at(u + 1) or {
							comp_buf.destroy()
							unsafe {
								comp_id.free()
								queue.free()
							}
							return err
						}
						for idx := s; idx < e; idx++ {
							v := g.neighbors.at(idx) or {
								comp_buf.destroy()
								unsafe {
									comp_id.free()
									queue.free()
								}
								return err
							}
							if comp_id[v] == -1 {
								comp_id[v] = cid
								queue << v
							}
						}
					}
				}
			}
			unsafe { queue.free() }
			for i := 0; i < n; i++ {
				comp_buf.set(i, comp_id[i]) or {
					comp_buf.destroy()
					unsafe { comp_id.free() }
					return err
				}
			}
			unsafe { comp_id.free() }
			return Components{
				gid:         g.gid
				kind:        kind
				n_nodes:     n
				n_comps:     n_comps
				comp_buf:    comp_buf
				initialized: true
			}
		}
		.weakly_connected {
			mut parent := []int{len: n, init: index}
			mut rank := []int{len: n, init: 0}
			mut root_map := []int{len: n, init: -1}
			if g.has_arc_bufs {
				for u := 0; u < n; u++ {
					if (u & 255) == 0 {
						check_ctx(ctx) or {
							comp_buf.destroy()
							unsafe {
								parent.free()
								rank.free()
								root_map.free()
							}
							return err
						}
					}
					s := g.offsets.at(u) or {
						comp_buf.destroy()
						unsafe {
							parent.free()
							rank.free()
							root_map.free()
						}
						return err
					}
					e := g.offsets.at(u + 1) or {
						comp_buf.destroy()
						unsafe {
							parent.free()
							rank.free()
							root_map.free()
						}
						return err
					}
					for idx := s; idx < e; idx++ {
						v := g.neighbors.at(idx) or {
							comp_buf.destroy()
							unsafe {
								parent.free()
								rank.free()
								root_map.free()
							}
							return err
						}
						dsu_union(mut parent, mut rank, u, v)
					}
				}
			}
			mut n_comps := 0
			for i := 0; i < n; i++ {
				r := dsu_find(mut parent, i)
				if root_map[r] == -1 {
					root_map[r] = n_comps
					n_comps++
				}
				comp_buf.set(i, root_map[r]) or {
					comp_buf.destroy()
					unsafe {
						parent.free()
						rank.free()
						root_map.free()
					}
					return err
				}
			}
			unsafe {
				parent.free()
				rank.free()
				root_map.free()
			}
			return Components{
				gid:         g.gid
				kind:        kind
				n_nodes:     n
				n_comps:     n_comps
				comp_buf:    comp_buf
				initialized: true
			}
		}
		.strongly_connected {
			if g.dir != .directed {
				comp_buf.destroy()
				return errors.new_literal(err_directed_required, .invalid_input, 'strongly_connected requires a directed graph')
			}
			mut dfn := []int{len: n, init: -1}
			mut low := []int{len: n, init: 0}
			mut on_stack := []bool{len: n, init: false}
			mut tarjan_stack := []int{cap: n}
			mut call_stack := []TarjanFrame{cap: n}
			mut comp_id := []int{len: n, init: -1}
			mut timer := 0
			mut n_comps := 0
			for root := 0; root < n; root++ {
				if dfn[root] != -1 {
					continue
				}
				check_ctx(ctx) or {
					comp_buf.destroy()
					unsafe {
						dfn.free()
						low.free()
						on_stack.free()
						tarjan_stack.free()
						call_stack.free()
						comp_id.free()
					}
					return err
				}
				dfn[root] = timer
				low[root] = timer
				timer++
				on_stack[root] = true
				tarjan_stack << root
				rs := g.offsets.at(root) or {
					comp_buf.destroy()
					unsafe {
						dfn.free()
						low.free()
						on_stack.free()
						tarjan_stack.free()
						call_stack.free()
						comp_id.free()
					}
					return err
				}
				re := g.offsets.at(root + 1) or {
					comp_buf.destroy()
					unsafe {
						dfn.free()
						low.free()
						on_stack.free()
						tarjan_stack.free()
						call_stack.free()
						comp_id.free()
					}
					return err
				}
				call_stack << TarjanFrame{
					u:        root
					edge_idx: rs
					end_idx:  re
				}
				for call_stack.len > 0 {
					check_ctx(ctx) or {
						comp_buf.destroy()
						unsafe {
							dfn.free()
							low.free()
							on_stack.free()
							tarjan_stack.free()
							call_stack.free()
							comp_id.free()
						}
						return err
					}
					top_idx := call_stack.len - 1
					u := call_stack[top_idx].u
					e_idx := call_stack[top_idx].edge_idx
					e_end := call_stack[top_idx].end_idx
					if e_idx < e_end {
						call_stack[top_idx].edge_idx = e_idx + 1
						v := g.neighbors.at(e_idx) or {
							comp_buf.destroy()
							unsafe {
								dfn.free()
								low.free()
								on_stack.free()
								tarjan_stack.free()
								call_stack.free()
								comp_id.free()
							}
							return err
						}
						if dfn[v] == -1 {
							dfn[v] = timer
							low[v] = timer
							timer++
							on_stack[v] = true
							tarjan_stack << v
							vs := g.offsets.at(v) or {
								comp_buf.destroy()
								unsafe {
									dfn.free()
									low.free()
									on_stack.free()
									tarjan_stack.free()
									call_stack.free()
									comp_id.free()
								}
								return err
							}
							ve := g.offsets.at(v + 1) or {
								comp_buf.destroy()
								unsafe {
									dfn.free()
									low.free()
									on_stack.free()
									tarjan_stack.free()
									call_stack.free()
									comp_id.free()
								}
								return err
							}
							call_stack << TarjanFrame{
								u:        v
								edge_idx: vs
								end_idx:  ve
							}
						} else if on_stack[v] && dfn[v] < low[u] {
							low[u] = dfn[v]
						}
					} else {
						call_stack.delete_last()
						if call_stack.len > 0 {
							p := call_stack[call_stack.len - 1].u
							if low[u] < low[p] {
								low[p] = low[u]
							}
						}
						if low[u] == dfn[u] {
							cid := n_comps
							n_comps++
							for {
								w := tarjan_stack[tarjan_stack.len - 1]
								tarjan_stack.delete_last()
								on_stack[w] = false
								comp_id[w] = cid
								if w == u {
									break
								}
							}
						}
					}
				}
			}
			unsafe {
				dfn.free()
				low.free()
				on_stack.free()
				tarjan_stack.free()
				call_stack.free()
			}
			for i := 0; i < n; i++ {
				comp_buf.set(i, comp_id[i]) or {
					comp_buf.destroy()
					unsafe { comp_id.free() }
					return err
				}
			}
			unsafe { comp_id.free() }
			return Components{
				gid:         g.gid
				kind:        kind
				n_nodes:     n
				n_comps:     n_comps
				comp_buf:    comp_buf
				initialized: true
			}
		}
		.unset {
			comp_buf.destroy()
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset component kind')
		}
	}
}

// bfs_distances_into runs BFS from `source` using caller-owned bounded `frontier`,
// writing hop distances (`-1` if unreachable) into `dst` (error-atomic on invalid
// inputs or frontier capacity overflow; clears `frontier` before returning on overflow).
pub fn (g &CsrGraph) bfs_distances_into(ctx &bctx.Context, source NodeId, mut frontier Frontier, mut dst []int) !int {
	s := g.validate_node(source)!
	if !frontier.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized frontier')
	}
	check_ctx(ctx)!
	if dst.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice length must equal node_count')
	}
	if frontier.max_nodes() < g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier max_nodes smaller than graph node_count')
	}
	// vlint:allow(mem-into-direct-alloc): Legacy signature has no distance scratch; cancellation or frontier overflow must leave dst unchanged.
	mut tmp_dist := []int{len: g.n_nodes, init: -1}
	frontier.clear()
	init_outcome := frontier.try_push(s) or {
		unsafe { tmp_dist.free() }
		return err
	}
	if init_outcome == .full {
		frontier.clear()
		unsafe { tmp_dist.free() }
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier capacity exceeded')
	}
	tmp_dist[s] = 0
	mut reached_count := 1
	for {
		u := frontier.pop() or { break }
		check_ctx(ctx) or {
			unsafe { tmp_dist.free() }
			return err
		}
		if g.has_arc_bufs {
			start := g.offsets.at(u) or {
				unsafe { tmp_dist.free() }
				return err
			}
			end := g.offsets.at(u + 1) or {
				unsafe { tmp_dist.free() }
				return err
			}
			for e := start; e < end; e++ {
				v := g.neighbors.at(e) or {
					unsafe { tmp_dist.free() }
					return err
				}
				if tmp_dist[v] == -1 {
					outcome := frontier.try_push(v) or {
						unsafe { tmp_dist.free() }
						return err
					}
					if outcome == .full {
						frontier.clear()
						unsafe { tmp_dist.free() }
						return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier capacity exceeded')
					}
					tmp_dist[v] = tmp_dist[u] + 1
					reached_count++
				}
			}
		}
	}
	for i := 0; i < g.n_nodes; i++ {
		dst[i] = tmp_dist[i]
	}
	unsafe { tmp_dist.free() }
	return reached_count
}

fn int_slices_overlap(a []int, b []int) bool {
	if a.len == 0 || b.len == 0 {
		return false
	}
	a_start := uint(a.data)
	b_start := uint(b.data)
	a_bytes := uint(a.len) * uint(sizeof(int))
	b_bytes := uint(b.len) * uint(sizeof(int))
	if a_start <= b_start {
		return (b_start - a_start) < a_bytes
	}
	return (a_start - b_start) < b_bytes
}

fn (g &CsrGraph) bfs_distances_fill(ctx &bctx.Context, s int, mut frontier Frontier, mut dist []int) !int {
	mut ok := false
	defer {
		if !ok {
			frontier.clear()
		}
	}
	for i := 0; i < g.n_nodes; i++ {
		dist[i] = -1
	}
	frontier.clear()
	init_outcome := frontier.try_push(s)!
	if init_outcome == .full {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier capacity exceeded')
	}
	dist[s] = 0
	mut reached_count := 1
	for {
		u := frontier.pop() or { break }
		check_ctx(ctx)!
		if g.has_arc_bufs {
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			for e := start; e < end; e++ {
				v := g.neighbors.at(e)!
				if dist[v] == -1 {
					outcome := frontier.try_push(v)!
					if outcome == .full {
						return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier capacity exceeded')
					}
					dist[v] = dist[u] + 1
					reached_count++
				}
			}
		}
	}
	ok = true
	return reached_count
}

// bfs_distances_into_with_scratch runs BFS from `source` using caller-owned
// bounded `frontier` and reusable `scratch` buffer, writing hop distances
// (`-1` if unreachable) into `dst`. Performs zero heap allocations on valid
// succeeding calls (error returns allocate an `IError` object) and preserves
// error atomicity on `dst`: all validation runs first (including rejecting
// overlapping `scratch` and `dst` with `err_invalid_policy`), and results are
// staged in `scratch` before copying into `dst`. Clears `frontier` on every
// error exit during traversal (including mid-traversal `ctx` cancellation and
// frontier capacity overflow).
pub fn (g &CsrGraph) bfs_distances_into_with_scratch(ctx &bctx.Context, source NodeId, mut frontier Frontier, mut scratch []int, mut dst []int) !int {
	s := g.validate_node(source)!
	if !frontier.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized frontier')
	}
	check_ctx(ctx)!
	if dst.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice length must equal node_count')
	}
	if scratch.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch slice length must equal node_count')
	}
	if int_slices_overlap(scratch, dst) {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'scratch and destination slices must not overlap')
	}
	if frontier.max_nodes() < g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier max_nodes smaller than graph node_count')
	}
	reached_count := g.bfs_distances_fill(ctx, s, mut frontier, mut scratch)!
	for i := 0; i < g.n_nodes; i++ {
		dst[i] = scratch[i]
	}
	return reached_count
}

// bfs_distances_in_place runs BFS from `source` using caller-owned bounded
// `frontier`, writing hop distances (`-1` if unreachable) directly into `dst`
// with zero heap allocations on valid succeeding calls (error returns allocate
// an `IError` object).
//
// WARNING: unlike `bfs_distances_into` and `bfs_distances_into_with_scratch`,
// this method is NOT error-atomic on `dst` once validation succeeds: partial
// distances may remain in `dst` if `ctx` is canceled or `frontier` overflows
// mid-traversal. Pass only a private caller-owned scratch buffer. Clears
// `frontier` on every error exit during traversal (including mid-traversal
// `ctx` cancellation and frontier capacity overflow).
pub fn (g &CsrGraph) bfs_distances_in_place(ctx &bctx.Context, source NodeId, mut frontier Frontier, mut dst []int) !int {
	s := g.validate_node(source)!
	if !frontier.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized frontier')
	}
	check_ctx(ctx)!
	if dst.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice length must equal node_count')
	}
	if frontier.max_nodes() < g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'frontier max_nodes smaller than graph node_count')
	}
	return g.bfs_distances_fill(ctx, s, mut frontier, mut dst)
}
