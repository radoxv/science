module graph

import base.context as bctx
import base.errors
import base.resources
import math
import memory

// max_dial_bucket_weight is the explicit hard ceiling on `ShortestPathConfig.max_weight`
// for `.dial_buckets` (`W + 1` circular buckets, worst-case time `O(E + V * (W + 1))`,
// classically `O(E + V * W)` for `W >= 1`).
pub const max_dial_bucket_weight = 65536

// max_exact_integer_distance is `2^53`, the largest integer path cost represented
// without rounding loss in `Path.total_cost()` (`f64`).
const max_exact_integer_distance = i64(1) << 53

// ShortestPathAlgorithm selects the explicit shortest-path solver.
// Zero value `.unset` fails closed.
pub enum ShortestPathAlgorithm {
	unset
	bfs_unweighted
	dijkstra
	bellman_ford
	dag_dp
	zero_one_bfs
	dial_buckets
	bfs_direction_optimizing
}

// ShortestPathConfig configures the shortest-path algorithm, explicit
// `base.resources.Limit` relaxation ceiling (`.finite_limit(n)` or `.unlimited_limit()`;
// zero value `.unset` fails closed), `max_weight` (`W`, required for `.dial_buckets`
// with `0 <= W <= max_dial_bucket_weight`, forbidden for other algorithms), and
// `bfs_alpha` / `bfs_beta` (both required and positive for `.bfs_direction_optimizing`,
// forbidden for other algorithms).
pub struct ShortestPathConfig {
pub:
	algorithm       ShortestPathAlgorithm
	max_relaxations resources.Limit
	max_weight      ?int
	bfs_alpha       ?int
	bfs_beta        ?int
}

// validate verifies that `algorithm`, `max_relaxations`, `max_weight`, and
// `bfs_alpha` / `bfs_beta` are explicitly and consistently configured.
pub fn (c ShortestPathConfig) validate() ! {
	if c.algorithm == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset shortest path algorithm')
	}
	c.max_relaxations.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset max_relaxations limit')
	}
	if c.algorithm == .dial_buckets {
		mw := c.max_weight or {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'dial_buckets requires explicit max_weight')
		}
		if mw < 0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'dial_buckets max_weight must be non-negative')
		}
		if mw > max_dial_bucket_weight {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'dial_buckets max_weight exceeds max_dial_bucket_weight')
		}
	} else if c.max_weight != none {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_weight is only valid for dial_buckets')
	}
	if c.algorithm == .bfs_direction_optimizing {
		alpha := c.bfs_alpha or {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_direction_optimizing requires explicit bfs_alpha')
		}
		beta := c.bfs_beta or {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_direction_optimizing requires explicit bfs_beta')
		}
		if alpha <= 0 || beta <= 0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_direction_optimizing bfs_alpha and bfs_beta must be positive')
		}
	} else if c.bfs_alpha != none || c.bfs_beta != none {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_alpha and bfs_beta are only valid for bfs_direction_optimizing')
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

// strict_zero_one_bfs_config returns a validated 0-1 BFS preset (`O(V + E)` using a
// fixed preallocated circular deque; requires finite integer edge weights in `{0, 1}`).
pub fn strict_zero_one_bfs_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .zero_one_bfs
		max_relaxations: resources.unlimited_limit()
	}
}

// strict_dial_config returns a validated Dial circular-bucket preset (`W + 1` circular
// buckets, worst-case `O(E + V * (W + 1))` — classically `O(E + V * W)` for `W >= 1` —
// where `W = max_weight`; requires finite integer edge weights in `[0, max_weight]`
// with `0 <= max_weight <= max_dial_bucket_weight`).
pub fn strict_dial_config(max_weight int) !ShortestPathConfig {
	cfg := ShortestPathConfig{
		algorithm:       .dial_buckets
		max_relaxations: resources.unlimited_limit()
		max_weight:      max_weight
	}
	cfg.validate()!
	return cfg
}

// strict_bfs_direction_optimizing_config returns a validated Beamer direction-optimizing
// unweighted shortest-path preset (`bfs_alpha = 14`, `bfs_beta = 24`, unlimited relaxations).
pub fn strict_bfs_direction_optimizing_config() ShortestPathConfig {
	return ShortestPathConfig{
		algorithm:       .bfs_direction_optimizing
		max_relaxations: resources.unlimited_limit()
		bfs_alpha:       14
		bfs_beta:        24
	}
}

// strict_bfs_direction_optimizing_config_with returns a validated Beamer
// direction-optimizing shortest-path config with explicit `alpha`, `beta`, and
// `max_relaxations` budget.
pub fn strict_bfs_direction_optimizing_config_with(alpha int, beta int, max_relaxations resources.Limit) !ShortestPathConfig {
	cfg := ShortestPathConfig{
		algorithm:       .bfs_direction_optimizing
		max_relaxations: max_relaxations
		bfs_alpha:       alpha
		bfs_beta:        beta
	}
	cfg.validate()!
	return cfg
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

fn validate_graph_small_int_weights(g &CsrGraph, max_w int) ! {
	if g.has_non_finite {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite edge weight rejected')
	}
	if g.has_neg {
		return errors.new_literal(err_negative_weight, .invalid_input, 'negative edge weight rejected')
	}
	if g.has_non_int {
		return errors.new_literal(err_invalid_weight, .invalid_input, 'non-integer edge weight rejected')
	}
	if g.max_w > f64(max_w) {
		return errors.new_literal(err_invalid_weight, .invalid_input, 'edge weight exceeds max_weight')
	}
}

@[inline]
fn decode_small_int_weight(w f64, max_w int) !int {
	if math.is_nan(w) || math.is_inf(w, 0) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite edge weight rejected')
	}
	if w < 0.0 {
		return errors.new_literal(err_negative_weight, .invalid_input, 'negative edge weight rejected')
	}
	if w > f64(max_w) {
		return errors.new_literal(err_invalid_weight, .invalid_input, 'edge weight exceeds max_weight')
	}
	wi := int(w)
	if f64(wi) != w {
		return errors.new_literal(err_invalid_weight, .invalid_input, 'non-integer edge weight rejected')
	}
	return wi
}

@[inline]
fn checked_add_exact_dist(cur i64, w i64, max_dist i64) !i64 {
	if cur < 0 || w < 0 || cur > max_dist || w > max_dist - cur {
		return errors.new_literal(err_overflow, .invalid_input, 'shortest path integer distance overflow')
	}
	return cur + w
}

fn (g &CsrGraph) shortest_path_zero_one_bfs(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig) !Path {
	validate_graph_small_int_weights(g, 1)!
	// Each non-source vertex can be enqueued at most once at the back (d+1) and
	// once at the front (d), so total pushes never exceed 2*V - 1 < 2*V.
	deque_cap_u64 := memory.checked_mul_u64(u64(g.n_nodes), 2) or {
		return errors.new_literal(err_overflow, .invalid_input, '0-1 bfs deque capacity overflow')
	}
	if deque_cap_u64 > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, '0-1 bfs deque capacity overflow')
	}
	deque_cap := int(deque_cap_u64)

	mut dist := []i64{len: g.n_nodes, init: max_i64}
	mut parent := []int{len: g.n_nodes, init: -1}
	mut settled := []bool{len: g.n_nodes, init: false}
	mut deque := []int{len: deque_cap, init: 0}
	defer {
		unsafe {
			dist.free()
			parent.free()
			settled.free()
			deque.free()
		}
	}

	dist[s] = 0
	deque[0] = s
	mut head := 0
	mut tail := 1
	if tail == deque_cap {
		tail = 0
	}
	mut deque_len := 1
	mut relaxed := u64(0)
	has_relax_lim := cfg.max_relaxations.kind() == .finite
	relax_lim := cfg.max_relaxations.value()

	for deque_len > 0 {
		u := deque[head]
		head++
		if head == deque_cap {
			head = 0
		}
		deque_len--
		check_ctx(ctx)!
		if settled[u] {
			continue
		}
		settled[u] = true
		if u == t {
			break
		}
		du := dist[u]
		if g.has_arc_bufs {
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			for e := start; e < end; e++ {
				relaxed++
				if has_relax_lim && relaxed > relax_lim {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_relaxations limit exceeded')
				}
				v := g.neighbors.at(e)!
				w := decode_small_int_weight(g.weights.at(e)!, 1)!
				nd := checked_add_exact_dist(du, i64(w), max_exact_integer_distance)!
				if nd < dist[v] {
					if deque_len >= deque_cap {
						return errors.new_literal(err_overflow, .invalid_input, '0-1 bfs deque capacity exceeded')
					}
					dist[v] = nd
					parent[v] = u
					if w == 0 {
						head = if head == 0 { deque_cap - 1 } else { head - 1 }
						deque[head] = v
					} else {
						deque[tail] = v
						tail++
						if tail == deque_cap {
							tail = 0
						}
					}
					deque_len++
				}
			}
		}
	}

	dt := dist[t]
	if dt == max_i64 {
		return build_unreachable_path(g, .zero_one_bfs, relaxed)
	}
	return build_reachable_path(g, .zero_one_bfs, s, t, parent, f64(dt), relaxed)
}

fn (g &CsrGraph) shortest_path_dial_buckets(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig, max_w int) !Path {
	validate_graph_small_int_weights(g, max_w)!
	num_buckets := max_w + 1

	mut dist := []i64{len: g.n_nodes, init: max_i64}
	mut parent := []int{len: g.n_nodes, init: -1}
	mut bucket_of := []int{len: g.n_nodes, init: -1}
	mut prev := []int{len: g.n_nodes, init: -1}
	mut next := []int{len: g.n_nodes, init: -1}
	mut head := []int{len: num_buckets, init: -1}
	defer {
		unsafe {
			dist.free()
			parent.free()
			bucket_of.free()
			prev.free()
			next.free()
			head.free()
		}
	}

	dist[s] = 0
	head[0] = s
	bucket_of[s] = 0
	mut queued := 1
	mut cur_bucket := 0
	mut relaxed := u64(0)
	has_relax_lim := cfg.max_relaxations.kind() == .finite
	relax_lim := cfg.max_relaxations.value()

	for queued > 0 {
		mut scanned := 0
		for head[cur_bucket] == -1 {
			cur_bucket++
			if cur_bucket == num_buckets {
				cur_bucket = 0
			}
			scanned++
			if scanned >= num_buckets {
				break
			}
		}
		u := head[cur_bucket]
		if u == -1 {
			break
		}
		nu := next[u]
		head[cur_bucket] = nu
		if nu != -1 {
			prev[nu] = -1
		}
		prev[u] = -1
		next[u] = -1
		bucket_of[u] = -1
		queued--

		check_ctx(ctx)!
		if u == t {
			break
		}
		du := dist[u]
		if g.has_arc_bufs {
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			for e := start; e < end; e++ {
				relaxed++
				if has_relax_lim && relaxed > relax_lim {
					return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_relaxations limit exceeded')
				}
				v := g.neighbors.at(e)!
				w := decode_small_int_weight(g.weights.at(e)!, max_w)!
				nd := checked_add_exact_dist(du, i64(w), max_exact_integer_distance)!
				if nd < dist[v] {
					old_b := bucket_of[v]
					if old_b != -1 {
						pv := prev[v]
						nv := next[v]
						if pv != -1 {
							next[pv] = nv
						} else {
							head[old_b] = nv
						}
						if nv != -1 {
							prev[nv] = pv
						}
						prev[v] = -1
						next[v] = -1
						bucket_of[v] = -1
						queued--
					}
					dist[v] = nd
					parent[v] = u
					// Since cur_bucket == du % num_buckets and 0 <= w < num_buckets,
					// (du + w) % num_buckets avoids 64-bit integer division.
					mut nb := cur_bucket + w
					if nb >= num_buckets {
						nb -= num_buckets
					}
					oh := head[nb]
					prev[v] = -1
					next[v] = oh
					if oh != -1 {
						prev[oh] = v
					}
					head[nb] = v
					bucket_of[v] = nb
					queued++
				}
			}
		}
	}

	dt := dist[t]
	if dt == max_i64 {
		return build_unreachable_path(g, .dial_buckets, relaxed)
	}
	return build_reachable_path(g, .dial_buckets, s, t, parent, f64(dt), relaxed)
}

// shortest_path computes a shortest path from `source` to `target` using `cfg`,
// rejecting cross-graph NodeIds, negative weights in Dijkstra / 0-1 BFS / Dial,
// non-integer or out-of-range weights in 0-1 BFS / Dial, source-reachable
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
		.zero_one_bfs {
			return g.shortest_path_zero_one_bfs(ctx, s, t, cfg)
		}
		.dial_buckets {
			mw := cfg.max_weight or {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'dial_buckets requires explicit max_weight')
			}
			return g.shortest_path_dial_buckets(ctx, s, t, cfg, mw)
		}
		.bfs_direction_optimizing {
			return g.shortest_path_bfs_direction_optimizing(ctx, s, t, cfg, unsafe { nil })
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset shortest path algorithm')
		}
	}
}
