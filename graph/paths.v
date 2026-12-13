module graph

import base.context as bctx
import base.errors
import base.resources
import math
import memory

// ShortestPathAlgorithm selects the explicit shortest-path solver.
// Zero value `.unset` fails closed.
pub enum ShortestPathAlgorithm {
	unset
	bfs_unweighted
	dijkstra
	bellman_ford
	dag_dp
}

// ShortestPathConfig configures the shortest-path algorithm and explicit
// `base.resources.Limit` relaxation ceiling (`.finite_limit(n)` or `.unlimited_limit()`;
// zero value `.unset` fails closed).
pub struct ShortestPathConfig {
pub:
	algorithm       ShortestPathAlgorithm
	max_relaxations resources.Limit
}

// validate verifies that `algorithm` and `max_relaxations` are explicitly configured.
pub fn (c ShortestPathConfig) validate() ! {
	if c.algorithm == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset shortest path algorithm')
	}
	c.max_relaxations.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset max_relaxations limit')
	}
}

// strict_dijkstra_config returns a validated Dijkstra preset (non-negative weights, unlimited relaxations).
pub fn strict_dijkstra_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .dijkstra
		max_relaxations: resources.unlimited_limit()
	}
}

// strict_bellman_ford_config returns a validated Bellman-Ford preset (explicit negative weights + cycle detection).
pub fn strict_bellman_ford_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.unlimited_limit()
	}
}

// strict_dag_dp_config returns a validated linear-time DAG shortest-path preset.
pub fn strict_dag_dp_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .dag_dp
		max_relaxations: resources.unlimited_limit()
	}
}

// strict_bfs_config returns a validated unweighted BFS shortest-path preset.
pub fn strict_bfs_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .bfs_unweighted
		max_relaxations: resources.unlimited_limit()
	}
}

// Path owns the algorithmic outcome, vertex sequence, and declared cost of a
// shortest-path query on a specific CsrGraph.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Path {
mut:
	gid         u64
	ver         u64
	algo        ShortestPathAlgorithm
	reachable   bool
	cost        f64
	relaxed     u64
	n_nodes     int
	nodes_buf   memory.Buffer[int]
	has_buf     bool
	initialized bool
}

// is_valid reports whether p holds a live Path outcome.
pub fn (p &Path) is_valid() bool {
	return p.initialized && p.gid != 0 && p.algo != .unset
}

// is_reachable reports whether a path from source to target exists.
pub fn (p &Path) is_reachable() bool {
	return p.is_valid() && p.reachable
}

// algorithm returns the ShortestPathAlgorithm that produced p.
pub fn (p &Path) algorithm() ShortestPathAlgorithm {
	return if p.is_valid() { p.algo } else { .unset }
}

// len returns the number of vertices along the path (0 if unreachable or uninitialized).
pub fn (p &Path) len() int {
	return if p.is_reachable() { p.n_nodes } else { 0 }
}

// relaxed_edges returns the number of edge relaxations executed by the algorithm.
pub fn (p &Path) relaxed_edges() u64 {
	return if p.is_valid() { p.relaxed } else { 0 }
}

// total_cost returns the path cost, failing closed with `err_unreachable` when unreachable.
pub fn (p &Path) total_cost() !f64 {
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized path')
	}
	if !p.reachable {
		return errors.new_literal(err_unreachable, .not_found, 'target vertex is unreachable')
	}
	return p.cost
}

// node_at returns the graph-scoped NodeId at position `index` along a reachable path.
pub fn (p &Path) node_at(index int) !NodeId {
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized path')
	}
	if !p.reachable {
		return errors.new_literal(err_unreachable, .not_found, 'target vertex is unreachable')
	}
	if index < 0 || index >= p.n_nodes || !p.has_buf {
		return errors.new_literal(err_invalid_node, .invalid_input, 'path node index out of bounds')
	}
	idx := p.nodes_buf.at(index)!
	return NodeId{
		gid:   p.gid
		idx:   idx
		valid: true
	}
}

// copy_nodes_into copies vertex indices along a reachable path into `dst` (error-atomic).
pub fn (p &Path) copy_nodes_into(mut dst []int) !int {
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized path')
	}
	if !p.reachable {
		return errors.new_literal(err_unreachable, .not_found, 'target vertex is unreachable')
	}
	if dst.len < p.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice too small for path')
	}
	for i := 0; i < p.n_nodes; i++ {
		dst[i] = p.nodes_buf.at(i)!
	}
	return p.n_nodes
}

// destroy releases owned path storage idempotently.
pub fn (mut p Path) destroy() {
	if p.has_buf {
		p.nodes_buf.destroy()
	}
	p = Path{}
}

fn check_ctx(ctx &bctx.Context) ! {
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_deadline_exceeded {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'context deadline exceeded')
		}
		return errors.new_literal(err_canceled, .canceled, 'context canceled')
	}
}

fn check_relax_limit(relaxed u64, lim resources.Limit) ! {
	if lim.kind() == .finite && relaxed > lim.value() {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_relaxations limit exceeded')
	}
}

struct DijkstraItem {
	dist f64
	node int
}

fn heap_push(mut heap []DijkstraItem, item DijkstraItem) {
	heap << item
	mut i := heap.len - 1
	for i > 0 {
		p := (i - 1) / 2
		if heap[p].dist <= heap[i].dist {
			break
		}
		tmp := heap[p]
		heap[p] = heap[i]
		heap[i] = tmp
		i = p
	}
}

fn heap_pop(mut heap []DijkstraItem) DijkstraItem {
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
			if right < heap.len && heap[right].dist < heap[left].dist {
				smallest = right
			}
			if heap[i].dist <= heap[smallest].dist {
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

fn build_reachable_path(g &CsrGraph, algo ShortestPathAlgorithm, s int, t int, parent []int, cost f64, relaxed u64) !Path {
	mut rev := []int{cap: g.n_nodes}
	mut cur := t
	for steps := 0; cur != -1 && steps < g.n_nodes; steps++ {
		rev << cur
		if cur == s {
			break
		}
		cur = parent[cur]
	}
	if rev.len == 0 || rev[rev.len - 1] != s {
		unsafe { rev.free() }
		return errors.new_literal(err_unreachable, .not_found, 'failed to reconstruct path')
	}
	mut nodes_buf := memory.buffer[int](rev.len) or {
		unsafe { rev.free() }
		return translate_mem_err(err)
	}
	for i := 0; i < rev.len; i++ {
		nodes_buf.set(i, rev[rev.len - 1 - i]) or {
			nodes_buf.destroy()
			unsafe { rev.free() }
			return err
		}
	}
	n_nodes := rev.len
	unsafe { rev.free() }
	return Path{
		gid:         g.gid
		ver:         g.ver
		algo:        algo
		reachable:   true
		cost:        cost
		relaxed:     relaxed
		n_nodes:     n_nodes
		nodes_buf:   nodes_buf
		has_buf:     true
		initialized: true
	}
}

fn build_unreachable_path(g &CsrGraph, algo ShortestPathAlgorithm, relaxed u64) Path {
	return Path{
		gid:         g.gid
		ver:         g.ver
		algo:        algo
		reachable:   false
		cost:        0.0
		relaxed:     relaxed
		n_nodes:     0
		has_buf:     false
		initialized: true
	}
}

// shortest_path computes a shortest path from `source` to `target` using `cfg`,
// rejecting cross-graph NodeIds, negative weights in Dijkstra, source-reachable
// negative cycles in Bellman-Ford (disconnected unreachable negative cycles do not
// invalidate a valid source->target path), and cycles in DAG DP. Checks cooperative `ctx`.
pub fn (g &CsrGraph) shortest_path(ctx &bctx.Context, source NodeId, target NodeId, cfg ShortestPathConfig) !Path {
	cfg.validate()!
	s := g.validate_node(source)!
	t := g.validate_node(target)!
	check_ctx(ctx)!

	match cfg.algorithm {
		.bfs_unweighted {
			mut fr := new_frontier(g.n_nodes, g.n_nodes)!
			mut dist := []int{len: g.n_nodes, init: -1}
			mut parent := []int{len: g.n_nodes, init: -1}
			dist[s] = 0
			fr.push(s) or {
				fr.destroy()
				unsafe {
					dist.free()
					parent.free()
				}
				return err
			}
			mut relaxed := u64(0)
			for {
				u := fr.pop() or { break }
				check_ctx(ctx) or {
					fr.destroy()
					unsafe {
						dist.free()
						parent.free()
					}
					return err
				}
				if u == t {
					break
				}
				if g.has_arc_bufs {
					start := g.offsets.at(u) or {
						fr.destroy()
						unsafe {
							dist.free()
							parent.free()
						}
						return err
					}
					end := g.offsets.at(u + 1) or {
						fr.destroy()
						unsafe {
							dist.free()
							parent.free()
						}
						return err
					}
					for e := start; e < end; e++ {
						relaxed++
						check_relax_limit(relaxed, cfg.max_relaxations) or {
							fr.destroy()
							unsafe {
								dist.free()
								parent.free()
							}
							return err
						}
						v := g.neighbors.at(e) or {
							fr.destroy()
							unsafe {
								dist.free()
								parent.free()
							}
							return err
						}
						if dist[v] == -1 {
							dist[v] = dist[u] + 1
							parent[v] = u
							fr.push(v) or {
								fr.destroy()
								unsafe {
									dist.free()
									parent.free()
								}
								return err
							}
						}
					}
				}
			}
			fr.destroy()
			dt := dist[t]
			unsafe { dist.free() }
			if dt == -1 {
				unsafe { parent.free() }
				return build_unreachable_path(g, .bfs_unweighted, relaxed)
			}
			res := build_reachable_path(g, .bfs_unweighted, s, t, parent, f64(dt), relaxed) or {
				unsafe { parent.free() }
				return err
			}
			unsafe { parent.free() }
			return res
		}
		.dijkstra {
			if g.has_neg {
				return errors.new_literal(err_negative_weight, .invalid_input, 'dijkstra rejects negative edge weights')
			}
			mut dist := []f64{len: g.n_nodes, init: math.inf(1)}
			mut parent := []int{len: g.n_nodes, init: -1}
			mut heap := []DijkstraItem{cap: g.n_arcs + 1}
			dist[s] = 0.0
			heap_push(mut heap, DijkstraItem{ dist: 0.0, node: s })
			mut relaxed := u64(0)
			for heap.len > 0 {
				cur := heap_pop(mut heap)
				check_ctx(ctx) or {
					unsafe {
						dist.free()
						parent.free()
						heap.free()
					}
					return err
				}
				if cur.dist > dist[cur.node] {
					continue
				}
				if cur.node == t {
					break
				}
				if g.has_arc_bufs {
					start := g.offsets.at(cur.node) or {
						unsafe {
							dist.free()
							parent.free()
							heap.free()
						}
						return err
					}
					end := g.offsets.at(cur.node + 1) or {
						unsafe {
							dist.free()
							parent.free()
							heap.free()
						}
						return err
					}
					for e := start; e < end; e++ {
						relaxed++
						check_relax_limit(relaxed, cfg.max_relaxations) or {
							unsafe {
								dist.free()
								parent.free()
								heap.free()
							}
							return err
						}
						v := g.neighbors.at(e) or {
							unsafe {
								dist.free()
								parent.free()
								heap.free()
							}
							return err
						}
						w := g.weights.at(e) or {
							unsafe {
								dist.free()
								parent.free()
								heap.free()
							}
							return err
						}
						nd := cur.dist + w
						if !math.is_finite(nd) {
							unsafe {
								dist.free()
								parent.free()
								heap.free()
							}
							return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
						}
						if nd < dist[v] {
							dist[v] = nd
							parent[v] = cur.node
							heap_push(mut heap, DijkstraItem{ dist: nd, node: v })
						}
					}
				}
			}
			unsafe { heap.free() }
			dt := dist[t]
			unsafe { dist.free() }
			if math.is_inf(dt, 1) {
				unsafe { parent.free() }
				return build_unreachable_path(g, .dijkstra, relaxed)
			}
			res := build_reachable_path(g, .dijkstra, s, t, parent, dt, relaxed) or {
				unsafe { parent.free() }
				return err
			}
			unsafe { parent.free() }
			return res
		}
		.bellman_ford {
			mut dist := []f64{len: g.n_nodes, init: math.inf(1)}
			mut reached := []bool{len: g.n_nodes, init: false}
			mut parent := []int{len: g.n_nodes, init: -1}
			dist[s] = 0.0
			reached[s] = true
			mut relaxed := u64(0)
			mut last_updated := false
			for pass := 0; pass < g.n_nodes - 1; pass++ {
				check_ctx(ctx) or {
					unsafe {
						dist.free()
						reached.free()
						parent.free()
					}
					return err
				}
				last_updated = false
				if g.has_arc_bufs {
					for u := 0; u < g.n_nodes; u++ {
						if !reached[u] {
							continue
						}
						start := g.offsets.at(u) or {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						end := g.offsets.at(u + 1) or {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						for e := start; e < end; e++ {
							relaxed++
							check_relax_limit(relaxed, cfg.max_relaxations) or {
								unsafe {
									dist.free()
									reached.free()
									parent.free()
								}
								return err
							}
							v := g.neighbors.at(e) or {
								unsafe {
									dist.free()
									reached.free()
									parent.free()
								}
								return err
							}
							w := g.weights.at(e) or {
								unsafe {
									dist.free()
									reached.free()
									parent.free()
								}
								return err
							}
							nd := dist[u] + w
							if !math.is_finite(nd) {
								unsafe {
									dist.free()
									reached.free()
									parent.free()
								}
								return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
							}
							if !reached[v] || nd < dist[v] {
								dist[v] = nd
								reached[v] = true
								parent[v] = u
								last_updated = true
							}
						}
					}
				}
				if !last_updated {
					break
				}
			}
			if g.has_arc_bufs {
				check_ctx(ctx) or {
					unsafe {
						dist.free()
						reached.free()
						parent.free()
					}
					return err
				}
				for u := 0; u < g.n_nodes; u++ {
					if !reached[u] {
						continue
					}
					start := g.offsets.at(u) or {
						unsafe {
							dist.free()
							reached.free()
							parent.free()
						}
						return err
					}
					end := g.offsets.at(u + 1) or {
						unsafe {
							dist.free()
							reached.free()
							parent.free()
						}
						return err
					}
					for e := start; e < end; e++ {
						v := g.neighbors.at(e) or {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						w := g.weights.at(e) or {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						nd := dist[u] + w
						if !math.is_finite(nd) {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
						}
						if nd < dist[v] {
							unsafe {
								dist.free()
								reached.free()
								parent.free()
							}
							return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
						}
					}
				}
			}
			rt := reached[t]
			dt := dist[t]
			unsafe {
				dist.free()
				reached.free()
			}
			if !rt {
				unsafe { parent.free() }
				return build_unreachable_path(g, .bellman_ford, relaxed)
			}
			res := build_reachable_path(g, .bellman_ford, s, t, parent, dt, relaxed) or {
				unsafe { parent.free() }
				return err
			}
			unsafe { parent.free() }
			return res
		}
		.dag_dp {
			if g.dir != .directed {
				return errors.new_literal(err_directed_required, .invalid_input, 'dag_dp requires a directed graph')
			}
			order := kahn_order(g, ctx)!
			mut dist := []f64{len: g.n_nodes, init: math.inf(1)}
			mut reached := []bool{len: g.n_nodes, init: false}
			mut parent := []int{len: g.n_nodes, init: -1}
			dist[s] = 0.0
			reached[s] = true
			mut relaxed := u64(0)
			for u in order {
				check_ctx(ctx) or {
					unsafe {
						order.free()
						dist.free()
						reached.free()
						parent.free()
					}
					return err
				}
				if !reached[u] {
					continue
				}
				if g.has_arc_bufs {
					start := g.offsets.at(u) or {
						unsafe {
							order.free()
							dist.free()
							reached.free()
							parent.free()
						}
						return err
					}
					end := g.offsets.at(u + 1) or {
						unsafe {
							order.free()
							dist.free()
							reached.free()
							parent.free()
						}
						return err
					}
					for e := start; e < end; e++ {
						relaxed++
						check_relax_limit(relaxed, cfg.max_relaxations) or {
							unsafe {
								order.free()
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						v := g.neighbors.at(e) or {
							unsafe {
								order.free()
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						w := g.weights.at(e) or {
							unsafe {
								order.free()
								dist.free()
								reached.free()
								parent.free()
							}
							return err
						}
						nd := dist[u] + w
						if !math.is_finite(nd) {
							unsafe {
								order.free()
								dist.free()
								reached.free()
								parent.free()
							}
							return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
						}
						if !reached[v] || nd < dist[v] {
							dist[v] = nd
							reached[v] = true
							parent[v] = u
						}
					}
				}
			}
			unsafe { order.free() }
			rt := reached[t]
			dt := dist[t]
			unsafe {
				dist.free()
				reached.free()
			}
			if !rt {
				unsafe { parent.free() }
				return build_unreachable_path(g, .dag_dp, relaxed)
			}
			res := build_reachable_path(g, .dag_dp, s, t, parent, dt, relaxed) or {
				unsafe { parent.free() }
				return err
			}
			unsafe { parent.free() }
			return res
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset shortest path algorithm')
		}
	}
}
