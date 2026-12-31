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
		errors.destroy_error(err)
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

const bf_lo_cap = 36
const bf_hi_cap = 24
const bf_split_lo = math.ldexp(1.0, 500)
const bf_split_hi = math.ldexp(1.0, -12)

// exp_grow_compress adds finite binary64 value `b` to the exact Shewchuk non-overlapping
// floating-point expansion `src[src_off .. src_off + src_len]` and writes the compressed
// non-overlapping result into `dst[0 .. out_len]`, preserving every bit without rounding loss.
fn exp_grow_compress(src []f64, src_off int, src_len int, b f64, mut dst []f64, cap int) !int {
	mut q := b
	mut k := 0
	for i := 0; i < src_len; i++ {
		a := src[src_off + i]
		s := q + a
		if !math.is_finite(s) {
			return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
		}
		v := s - q
		e := (q - (s - v)) + (a - v)
		if e != 0.0 {
			if k >= cap {
				return errors.new_literal(err_overflow, .invalid_input, 'shortest path expansion overflow')
			}
			dst[k] = e
			k++
		}
		q = s
	}
	if q != 0.0 {
		if k >= cap {
			return errors.new_literal(err_overflow, .invalid_input, 'shortest path expansion overflow')
		}
		dst[k] = q
		k++
	}
	if k <= 1 {
		return k
	}
	// Shewchuk Compress: top-down sweep followed by bottom-up sweep.
	mut q_top := dst[k - 1]
	mut bottom := k - 1
	for i := k - 2; i >= 0; i-- {
		a := dst[i]
		s := q_top + a
		if !math.is_finite(s) {
			return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
		}
		v := s - q_top
		h := (q_top - (s - v)) + (a - v)
		if h != 0.0 {
			dst[bottom] = s
			bottom--
			q_top = h
		} else {
			q_top = s
		}
	}
	dst[bottom] = q_top
	mut top := 0
	mut q_bot := dst[bottom]
	for i := bottom + 1; i < k; i++ {
		a := dst[i]
		s := a + q_bot
		if !math.is_finite(s) {
			return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
		}
		v := s - a
		h := (a - (s - v)) + (q_bot - v)
		if h != 0.0 {
			dst[top] = h
			top++
		}
		q_bot = s
	}
	if q_bot != 0.0 {
		dst[top] = q_bot
		top++
	}
	return top
}

// exp2_normalize enforces the two-tier exact representation invariant:
// - every limb in lo[0..lo_len] has 0 < |limb| < 2^500 (unit 1),
// - every limb in hi[0..hi_len] has |limb| >= 2^-12 (unit 2^512, true value >= 2^500),
// so whenever hi_len > 0, |hi * 2^512| >= 2^500 > |lo| strictly, and hi never overflows max_f64.
fn exp2_normalize(mut lo []f64, lo_len_in int, mut hi []f64, hi_len_in int, mut tmp_lo []f64, mut tmp_hi []f64) !(int, int) {
	mut l_len := lo_len_in
	mut h_len := hi_len_in
	for _ in 0 .. 4 {
		mut moved := false
		// Carry lo limbs with |limb| >= 2^500 into hi (scaled by 2^-512, exact).
		mut new_l := 0
		for i := 0; i < l_len; i++ {
			v := lo[i]
			if math.abs(v) >= bf_split_lo {
				h_len = exp_grow_compress(hi, 0, h_len, math.ldexp(v, -512), mut tmp_hi,
					bf_hi_cap)!
				for j := 0; j < h_len; j++ {
					hi[j] = tmp_hi[j]
				}
				moved = true
			} else {
				lo[new_l] = v
				new_l++
			}
		}
		l_len = new_l
		// Borrow hi limbs with |limb| < 2^-12 back into lo (scaled by 2^+512, exact).
		mut new_h := 0
		for i := 0; i < h_len; i++ {
			v := hi[i]
			if math.abs(v) < bf_split_hi {
				l_len = exp_grow_compress(lo, 0, l_len, math.ldexp(v, 512), mut tmp_lo,
					bf_lo_cap)!
				for j := 0; j < l_len; j++ {
					lo[j] = tmp_lo[j]
				}
				moved = true
			} else {
				hi[new_h] = v
				new_h++
			}
		}
		h_len = new_h
		if !moved {
			break
		}
	}
	return l_len, h_len
}

// exp2_add_f64 adds finite binary64 value `w` to two-tier expansion `(src_lo, src_hi)` at slot `s`
// and stores the normalized result into `(dst_lo, dst_hi)`.
fn exp2_add_f64(src_lo []f64, src_lo_off int, src_lo_len int, src_hi []f64, src_hi_off int, src_hi_len int, w f64, mut dst_lo []f64, mut dst_hi []f64, mut tmp_lo []f64, mut tmp_hi []f64) !(int, int) {
	if !math.is_finite(w) {
		return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
	}
	mut l_len := src_lo_len
	mut h_len := src_hi_len
	if w == 0.0 {
		for i := 0; i < l_len; i++ {
			dst_lo[i] = src_lo[src_lo_off + i]
		}
		for i := 0; i < h_len; i++ {
			dst_hi[i] = src_hi[src_hi_off + i]
		}
		return l_len, h_len
	}
	if math.abs(w) >= bf_split_lo {
		for i := 0; i < l_len; i++ {
			dst_lo[i] = src_lo[src_lo_off + i]
		}
		h_len = exp_grow_compress(src_hi, src_hi_off, h_len, math.ldexp(w, -512), mut dst_hi,
			bf_hi_cap)!
	} else {
		for i := 0; i < h_len; i++ {
			dst_hi[i] = src_hi[src_hi_off + i]
		}
		l_len = exp_grow_compress(src_lo, src_lo_off, l_len, w, mut dst_lo, bf_lo_cap)!
	}
	return exp2_normalize(mut dst_lo, l_len, mut dst_hi, h_len, mut tmp_lo, mut tmp_hi)
}

@[inline]
fn exp2_sign(lo []f64, lo_off int, lo_len int, hi []f64, hi_off int, hi_len int) int {
	if hi_len > 0 {
		return if hi[hi_off + hi_len - 1] < 0.0 { -1 } else { 1 }
	}
	if lo_len > 0 {
		return if lo[lo_off + lo_len - 1] < 0.0 { -1 } else { 1 }
	}
	return 0
}

// exp2_cmp compares normalized two-tier exact expansions `a` and `b`, returning
// -1 when a < b, 0 when a == b, and 1 when a > b (!int avoids V 0.5.3 !bool memdup).
fn exp2_cmp(a_lo []f64, a_lo_len int, a_hi []f64, a_hi_len int, b_lo []f64, b_lo_off int, b_lo_len int, b_hi []f64, b_hi_off int, b_hi_len int, mut s_lo []f64, mut s_hi []f64, mut tmp_lo []f64, mut tmp_hi []f64) !int {
	sa := exp2_sign(a_lo, 0, a_lo_len, a_hi, 0, a_hi_len)
	sb := exp2_sign(b_lo, b_lo_off, b_lo_len, b_hi, b_hi_off, b_hi_len)
	if sa != sb {
		return if sa < sb { -1 } else { 1 }
	}
	if sa == 0 {
		return 0
	}
	for i := 0; i < a_lo_len; i++ {
		s_lo[i] = a_lo[i]
	}
	for i := 0; i < a_hi_len; i++ {
		s_hi[i] = a_hi[i]
	}
	mut cur_l := a_lo_len
	mut cur_h := a_hi_len
	for j := 0; j < b_lo_len; j++ {
		cur_l = exp_grow_compress(s_lo, 0, cur_l, -b_lo[b_lo_off + j], mut tmp_lo, bf_lo_cap)!
		for i := 0; i < cur_l; i++ {
			s_lo[i] = tmp_lo[i]
		}
	}
	for j := 0; j < b_hi_len; j++ {
		cur_h = exp_grow_compress(s_hi, 0, cur_h, -b_hi[b_hi_off + j], mut tmp_hi, bf_hi_cap)!
		for i := 0; i < cur_h; i++ {
			s_hi[i] = tmp_hi[i]
		}
	}
	nl, nh := exp2_normalize(mut s_lo, cur_l, mut s_hi, cur_h, mut tmp_lo, mut tmp_hi)!
	return exp2_sign(s_lo, 0, nl, s_hi, 0, nh)
}

// exp_round_f64 correctly rounds a compressed non-overlapping Shewchuk expansion
// e[off .. off + len] (plus optional strict-magnitude sticky tail_sign in {-1, 0, +1})
// to IEEE-754 binary64 (round-to-nearest-even) without double rounding.
fn exp_round_f64(e []f64, off int, len int, extra_tail_sign int) f64 {
	if len == 0 {
		return 0.0
	}
	if len == 1 {
		return e[off]
	}
	hi := e[off + len - 1]
	lo := e[off + len - 2]
	tail_sign := if len >= 3 {
		if e[off + len - 3] < 0.0 { -1 } else { 1 }
	} else {
		extra_tail_sign
	}
	s := hi + lo
	v := s - hi
	err := (hi - (s - v)) + (lo - v)
	if err == 0.0 || tail_sign == 0 {
		return s
	}
	adj := math.nextafter(s, if err > 0.0 { math.inf(1) } else { math.inf(-1) })
	half_gap := 0.5 * math.abs(adj - s)
	if math.abs(err) == half_gap && ((err > 0.0 && tail_sign > 0) || (err < 0.0 && tail_sign < 0)) {
		return adj
	}
	return s
}

fn exp_grow_compress_fixed40(mut buf [40]f64, e_len int, b f64) int {
	if b == 0.0 {
		return e_len
	}
	mut q := b
	mut k := 0
	for i := 0; i < e_len; i++ {
		a := buf[i]
		s := q + a
		v := s - q
		err := (q - (s - v)) + (a - v)
		if err != 0.0 && k < 40 {
			buf[k] = err
			k++
		}
		q = s
	}
	if q != 0.0 && k < 40 {
		buf[k] = q
		k++
	}
	if k <= 1 {
		return k
	}
	mut q_top := buf[k - 1]
	mut bottom := k - 1
	for i := k - 2; i >= 0; i-- {
		a := buf[i]
		s := q_top + a
		v := s - q_top
		err := (q_top - (s - v)) + (a - v)
		if err != 0.0 {
			buf[bottom] = s
			bottom--
			q_top = err
		} else {
			q_top = s
		}
	}
	buf[bottom] = q_top
	mut top := 0
	mut q_bot := buf[bottom]
	for i := bottom + 1; i < k; i++ {
		a := buf[i]
		s := a + q_bot
		v := s - a
		err := (a - (s - v)) + (q_bot - v)
		if err != 0.0 {
			buf[top] = err
			top++
		}
		q_bot = s
	}
	if q_bot != 0.0 {
		buf[top] = q_bot
		top++
	}
	return top
}

fn exp2_to_f64(lo []f64, lo_off int, lo_len int, hi []f64, hi_off int, hi_len int, mut tmp_lo []f64, mut tmp_hi []f64) !f64 {
	_ = tmp_hi
	if hi_len == 0 {
		return exp_round_f64(lo, lo_off, lo_len, 0)
	}
	// If hi is a single limb near the 2^500 split boundary (<= 2^502) and lo is non-empty,
	// fold hi into lo via exact Shewchuk expansion so cross-tier cancellation preserves low limbs.
	if hi_len == 1 && math.abs(hi[hi_off]) <= math.ldexp(1.0, -10) && lo_len > 0 {
		merged_len := exp_grow_compress(lo, lo_off, lo_len, math.ldexp(hi[hi_off], 512), mut
			tmp_lo, bf_lo_cap)!
		return exp_round_f64(tmp_lo, 0, merged_len, 0)
	}
	if lo_len == 0 {
		return math.ldexp(exp_round_f64(hi, hi_off, hi_len, 0), 512)
	}
	// Unconditionally merge all lo limbs >= 2^-450 (scaled by 2^-512 into exact normal floats
	// >= 2^-962) with hi into a stack-allocated 40-limb Shewchuk expansion so cross-tier
	// combinations (e.g. hi_rem + lo crossing a rounding midpoint) are always exact regardless
	// of hi_top's magnitude; any lo limbs < 2^-450 are > 897 bits below 0.5*ulp and exact sticky.
	mut merged := [40]f64{}
	mut m_len := hi_len
	for i := 0; i < hi_len; i++ {
		merged[i] = hi[hi_off + i]
	}
	mut tail_sign := 0
	thresh_lo := math.ldexp(1.0, -450)
	for i := 0; i < lo_len; i++ {
		lv := lo[lo_off + i]
		if math.abs(lv) >= thresh_lo {
			m_len = exp_grow_compress_fixed40(mut merged, m_len, math.ldexp(lv, -512))
		} else {
			tail_sign = if lv < 0.0 { -1 } else { 1 }
		}
	}
	if m_len == 0 {
		return 0.0
	}
	if m_len == 1 {
		return math.ldexp(merged[0], 512)
	}
	hi_v := merged[m_len - 1]
	lo_v := merged[m_len - 2]
	ts := if m_len >= 3 {
		if merged[m_len - 3] < 0.0 { -1 } else { 1 }
	} else {
		tail_sign
	}
	s := hi_v + lo_v
	v := s - hi_v
	err := (hi_v - (s - v)) + (lo_v - v)
	mut rnd := s
	if err != 0.0 && ts != 0 {
		adj := math.nextafter(s, if err > 0.0 { math.inf(1) } else { math.inf(-1) })
		half_gap := 0.5 * math.abs(adj - s)
		if math.abs(err) == half_gap && ((err > 0.0 && ts > 0) || (err < 0.0 && ts < 0)) {
			rnd = adj
		}
	}
	return math.ldexp(rnd, 512)
}

fn checked_exp2_cells(count int, cap int) !int {
	if count == 0 {
		return 0
	}
	cells := memory.checked_mul_u64(u64(count), u64(cap)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_overflow, .invalid_input, 'bellman-ford exact expansion workspace overflow')
	}
	if cells > u64(max_int) || !memory.check_array_metadata_cap(int(cells), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'bellman-ford exact expansion workspace overflow')
	}
	return int(cells)
}

fn (g &CsrGraph) check_reachable_negative_cycle(ctx &bctx.Context, reached []bool, mut relaxed &u64, lim resources.Limit) ! {
	if !g.has_neg || !g.has_arc_bufs {
		return
	}
	n := g.n_nodes
	// Partition the reachable subgraph into strongly connected components (Tarjan).
	// Every cycle lies strictly inside a single SCC, isolating it from arbitrary
	// incoming prefix weights outside the SCC and doing 0 extra relaxations on DAGs.
	mut dfn := []int{len: n, init: -1}
	mut low := []int{len: n, init: 0}
	mut on_stack := []bool{len: n, init: false}
	mut tarjan_stack := []int{cap: n}
	mut call_stack := []TarjanFrame{cap: n}
	mut comp_id := []int{len: n, init: -1}
	mut comp_size := []int{cap: n}
	mut comp_has_neg := []bool{cap: n}
	defer {
		unsafe {
			dfn.free()
			low.free()
			on_stack.free()
			tarjan_stack.free()
			call_stack.free()
			comp_id.free()
			comp_size.free()
			comp_has_neg.free()
		}
	}
	n_comps := g.bf_partition_reachable(ctx, reached, mut dfn, mut low, mut on_stack,
		mut tarjan_stack, mut call_stack, mut comp_id, mut comp_size, mut comp_has_neg)!

	max_neg_scc := g.bf_flag_negative_components(reached, comp_id, comp_size, mut comp_has_neg)!
	if max_neg_scc == 0 {
		return
	}

	return g.bf_check_negative_components(ctx, comp_id, comp_size, comp_has_neg, n_comps, max_neg_scc, mut relaxed, lim)
}

// bellman_ford_exact_fallback recomputes exact shortest-path distances and an acyclic
// predecessor tree from `s` over `reached` using two-tier Shewchuk expansions sized
// strictly to `reached_n` when binary64 cancellation corrupted primary pass state.
fn (g &CsrGraph) bellman_ford_exact_fallback(ctx &bctx.Context, s int, t int, reached []bool, mut relaxed &u64, lim resources.Limit) !Path {
	n := g.n_nodes
	mut slot_of := []int{len: n, init: -1}
	mut reached_nodes := []int{cap: n}
	defer {
		unsafe {
			slot_of.free()
			reached_nodes.free()
		}
	}
	for u := 0; u < n; u++ {
		if reached[u] {
			slot_of[u] = reached_nodes.len
			reached_nodes << u
		}
	}
	r_n := reached_nodes.len
	lo_cells := checked_exp2_cells(r_n, bf_lo_cap)!
	hi_cells := checked_exp2_cells(r_n, bf_hi_cap)!
	mut d_lo := []f64{len: lo_cells, init: 0.0}
	mut d_hi := []f64{len: hi_cells, init: 0.0}
	mut d_lo_len := []int{len: r_n, init: 0}
	mut d_hi_len := []int{len: r_n, init: 0}
	mut seen := []bool{len: r_n, init: false}
	mut parent := []int{len: n, init: -1}
	mut cand_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut cand_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut s_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut s_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut t_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut t_hi := []f64{len: bf_hi_cap, init: 0.0}
	defer {
		unsafe {
			d_lo.free()
			d_hi.free()
			d_lo_len.free()
			d_hi_len.free()
			seen.free()
			parent.free()
			cand_lo.free()
			cand_hi.free()
			s_lo.free()
			s_hi.free()
			t_lo.free()
			t_hi.free()
		}
	}
	ss := slot_of[s]
	if ss < 0 {
		return build_unreachable_path(g, .bellman_ford, unsafe { *relaxed })
	}
	seen[ss] = true
	for _ in 0 .. r_n - 1 {
		check_ctx(ctx)!
		mut updated := false
		for ui := 0; ui < r_n; ui++ {
			if !seen[ui] {
				continue
			}
			u := reached_nodes[ui]
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			u_lo_off := ui * bf_lo_cap
			u_hi_off := ui * bf_hi_cap
			for e := start; e < end; e++ {
				unsafe {
					*relaxed = *relaxed + 1
				}
				check_relax_limit(unsafe { *relaxed }, lim)!
				v := g.neighbors.at(e)!
				vs := slot_of[v]
				if vs < 0 {
					continue
				}
				w := g.weights.at(e)!
				cl, ch := exp2_add_f64(d_lo, u_lo_off, d_lo_len[ui], d_hi, u_hi_off, d_hi_len[ui],
					w, mut cand_lo, mut cand_hi, mut t_lo, mut t_hi)!
				v_lo_off := vs * bf_lo_cap
				v_hi_off := vs * bf_hi_cap
				mut improved := !seen[vs]
				if !improved {
					cmp_res := exp2_cmp(cand_lo, cl, cand_hi, ch, d_lo, v_lo_off, d_lo_len[vs],
						d_hi, v_hi_off, d_hi_len[vs], mut s_lo, mut s_hi, mut t_lo, mut t_hi)!
					improved = cmp_res < 0
				}
				if improved {
					for i := 0; i < cl; i++ {
						d_lo[v_lo_off + i] = cand_lo[i]
					}
					for i := 0; i < ch; i++ {
						d_hi[v_hi_off + i] = cand_hi[i]
					}
					d_lo_len[vs] = cl
					d_hi_len[vs] = ch
					seen[vs] = true
					parent[v] = u
					updated = true
				}
			}
		}
		if !updated {
			break
		}
	}
	ts := slot_of[t]
	if ts < 0 || !seen[ts] {
		return build_unreachable_path(g, .bellman_ford, unsafe { *relaxed })
	}
	dt := exp2_to_f64(d_lo, ts * bf_lo_cap, d_lo_len[ts], d_hi, ts * bf_hi_cap, d_hi_len[ts], mut
		t_lo, mut t_hi)!
	if !math.is_finite(dt) {
		return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
	}
	return build_reachable_path(g, .bellman_ford, s, t, parent, dt, unsafe { *relaxed })
}

fn bf_exact_tree_path_cost(s int, t int, parent []int, parent_w []f64) !f64 {
	mut cur_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut cur_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut next_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut next_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut t_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut t_hi := []f64{len: bf_hi_cap, init: 0.0}
	defer {
		unsafe {
			cur_lo.free()
			cur_hi.free()
			next_lo.free()
			next_hi.free()
			t_lo.free()
			t_hi.free()
		}
	}
	mut cl := 0
	mut ch := 0
	mut cur := t
	mut steps := 0
	for cur != s {
		steps++
		if steps > parent.len || cur < 0 || cur >= parent.len {
			return errors.new_literal(err_unreachable, .invalid_input, 'broken shortest-path predecessor chain')
		}
		nl, nh := exp2_add_f64(cur_lo, 0, cl, cur_hi, 0, ch, parent_w[cur], mut next_lo, mut
			next_hi, mut t_lo, mut t_hi)!
		for i := 0; i < nl; i++ {
			cur_lo[i] = next_lo[i]
		}
		for i := 0; i < nh; i++ {
			cur_hi[i] = next_hi[i]
		}
		cl = nl
		ch = nh
		cur = parent[cur]
	}
	dt := exp2_to_f64(cur_lo, 0, cl, cur_hi, 0, ch, mut t_lo, mut t_hi)!
	if !math.is_finite(dt) {
		return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
	}
	return dt
}

// Owns the exact tree distances, expansion scratch, and repair queue.
struct BfExactTreeWorkspace {
mut:
	node_to_idx []int
	ex_lo       []f64
	ex_hi       []f64
	ex_lo_len   []int
	ex_hi_len   []int
	cand_lo     []f64
	cand_hi     []f64
	s_lo        []f64
	s_hi        []f64
	t_lo        []f64
	t_hi        []f64
	q           []int
	in_q        []bool
}

// bf_certify_exact_tree_edges builds exact two-tier tree distances E(x) along `order`
// (O(reached_n), 0 relaxations) and verifies E(v) <= E(u) + w on every reachable edge.
// When any edge strictly improves E(v), it runs warm-started FIFO SPFA exact repair
// directly from E (charging only affected edge relaxations against `max_relaxations`
// and updating `parent` in place, returning err_negative_cycle if still active after r_n
// rounds). Returns 0 on exact optimality (writing exact target cost to `exact_cost`).
fn (g &CsrGraph) bf_certify_exact_tree_edges(ctx &bctx.Context, t int, reached []bool, dist []f64, err_bnd []f64, mut parent []int, parent_w []f64, order []int, mut exact_cost &f64, mut relaxed &u64, lim resources.Limit) !int {
	r_n := order.len
	lo_cells := checked_exp2_cells(r_n, bf_lo_cap)!
	hi_cells := checked_exp2_cells(r_n, bf_hi_cap)!
	mut scratch := BfExactTreeWorkspace{
		node_to_idx: []int{len: g.n_nodes, init: -1}
		ex_lo:       []f64{len: lo_cells, init: 0.0}
		ex_hi:       []f64{len: hi_cells, init: 0.0}
		ex_lo_len:   []int{len: r_n, init: 0}
		ex_hi_len:   []int{len: r_n, init: 0}
		cand_lo:     []f64{len: bf_lo_cap, init: 0.0}
		cand_hi:     []f64{len: bf_hi_cap, init: 0.0}
		s_lo:        []f64{len: bf_lo_cap, init: 0.0}
		s_hi:        []f64{len: bf_hi_cap, init: 0.0}
		t_lo:        []f64{len: bf_lo_cap, init: 0.0}
		t_hi:        []f64{len: bf_hi_cap, init: 0.0}
		q:           []int{len: r_n, init: 0}
		in_q:        []bool{len: r_n, init: false}
	}
	defer {
		unsafe {
			scratch.node_to_idx.free()
			scratch.ex_lo.free()
			scratch.ex_hi.free()
			scratch.ex_lo_len.free()
			scratch.ex_hi_len.free()
			scratch.cand_lo.free()
			scratch.cand_hi.free()
			scratch.s_lo.free()
			scratch.s_hi.free()
			scratch.t_lo.free()
			scratch.t_hi.free()
			scratch.q.free()
			scratch.in_q.free()
		}
	}
	for k := 0; k < r_n; k++ {
		scratch.node_to_idx[order[k]] = k
	}
	for k := 1; k < r_n; k++ {
		if (k & 1023) == 0 {
			check_ctx(ctx)!
		}
		node := order[k]
		p := parent[node]
		p_idx := scratch.node_to_idx[p]
		if p_idx < 0 {
			return 1
		}
		cl, ch := exp2_add_f64(scratch.ex_lo, p_idx * bf_lo_cap, scratch.ex_lo_len[p_idx], scratch.ex_hi, p_idx * bf_hi_cap,
			scratch.ex_hi_len[p_idx], parent_w[node], mut scratch.cand_lo, mut scratch.cand_hi, mut scratch.t_lo, mut scratch.t_hi)!
		k_lo_off := k * bf_lo_cap
		k_hi_off := k * bf_hi_cap
		for i := 0; i < cl; i++ {
			scratch.ex_lo[k_lo_off + i] = scratch.cand_lo[i]
		}
		for i := 0; i < ch; i++ {
			scratch.ex_hi[k_hi_off + i] = scratch.cand_hi[i]
		}
		scratch.ex_lo_len[k] = cl
		scratch.ex_hi_len[k] = ch
	}
	seed_status, q_tail, q_len := g.bf_seed_exact_repair(ctx, reached, dist, err_bnd, mut parent, parent_w, mut scratch, mut relaxed, lim)!
	if seed_status != 0 {
		return 1
	}
	repair_status := g.bf_repair_exact_tree(ctx, order, mut parent, mut scratch, q_tail, q_len, mut relaxed, lim)!
	if repair_status != 0 {
		return 1
	}
	if reached[t] {
		t_idx := scratch.node_to_idx[t]
		if t_idx < 0 {
			return 1
		}
		dt := exp2_to_f64(scratch.ex_lo, t_idx * bf_lo_cap, scratch.ex_lo_len[t_idx], scratch.ex_hi, t_idx * bf_hi_cap,
			scratch.ex_hi_len[t_idx], mut scratch.t_lo, mut scratch.t_hi)!
		if !math.is_finite(dt) {
			return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
		}
		unsafe {
			*exact_cost = dt
		}
	}
	return 0
}

// bf_certify_tree_optimality verifies that `parent` forms a valid rooted spanning tree
// over `reached`, recomputes fresh sound error bounds along `parent` (eliminating stale
// predecessor bounds), and certifies global shortest-path optimality + zero reachable
// negative cycles via Bellman's optimality theorem across ALL reachable edges (both
// nonnegative and negative graphs). When interval overlap or >1e307 terms occur, it
// delegates to local exact certification + warm-started SPFA repair without discarding
// the spanning tree. Returns 0 when certified optimal (writing exact target cost to
// `exact_cost`), or 1 when full fallback + negative-cycle check must run.
fn (g &CsrGraph) bf_certify_tree_optimality(ctx &bctx.Context, s int, t int, reached []bool, dist []f64, mut parent []int, parent_w []f64, mut exact_cost &f64, mut relaxed &u64, lim resources.Limit) !int {
	if dist[s] != 0.0 || parent[s] != -1 {
		return 1
	}
	n := g.n_nodes
	mut state := []u8{len: n, init: u8(0)}
	mut order := []int{cap: n}
	mut stack := []int{cap: n}
	mut err_bnd := []f64{len: n, init: 0.0}
	defer {
		unsafe {
			state.free()
			order.free()
			stack.free()
			err_bnd.free()
		}
	}
	tree_status, ambiguous_tree := bf_bound_tree(s, reached, dist, parent, parent_w,
		mut state, mut order, mut stack, mut err_bnd)!
	if tree_status != 0 {
		return 1
	}
	mut has_ambiguous := ambiguous_tree
	if !has_ambiguous {
		edge_status, ambiguous_edge := g.bf_check_tree_edge_bounds(ctx, reached, dist,
			parent, parent_w, err_bnd)!
		if edge_status != 0 {
			return 1
		}
		has_ambiguous = ambiguous_edge
	}
	if has_ambiguous {
		return g.bf_certify_exact_tree_edges(ctx, t, reached, dist, err_bnd, mut parent, parent_w,
			order, mut exact_cost, mut relaxed, lim)!
	}
	if reached[t] {
		if err_bnd[t] > 0.0 {
			dt := bf_exact_tree_path_cost(s, t, parent, parent_w)!
			unsafe {
				*exact_cost = dt
			}
		} else {
			unsafe {
				*exact_cost = dist[t]
			}
		}
	}
	return 0
}

fn (g &CsrGraph) mark_reachable_bfs(ctx &bctx.Context, s int, mut reached []bool) ! {
	n := g.n_nodes
	for i := 0; i < n; i++ {
		reached[i] = false
	}
	mut q := []int{cap: n}
	defer {
		unsafe { q.free() }
	}
	reached[s] = true
	q << s
	mut head := 0
	for head < q.len {
		if (head & 255) == 0 {
			check_ctx(ctx)!
		}
		u := q[head]
		head++
		if g.has_arc_bufs {
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			for e := start; e < end; e++ {
				w := g.weights.at(e)!
				if !math.is_finite(w) {
					return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
				}
				v := g.neighbors.at(e)!
				if !reached[v] {
					reached[v] = true
					q << v
				}
			}
		}
	}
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
			return g.shortest_path_bfs_unweighted(ctx, s, t, cfg)
		}
		.dijkstra {
			return g.shortest_path_dijkstra(ctx, s, t, cfg)
		}
		.bellman_ford {
			return g.shortest_path_bellman_ford(ctx, s, t, cfg)
		}
		.dag_dp {
			return g.shortest_path_dag_dp(ctx, s, t, cfg)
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

fn (g &CsrGraph) shortest_path_bfs_unweighted(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig) !Path {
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

fn (g &CsrGraph) shortest_path_dijkstra(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig) !Path {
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

fn (g &CsrGraph) shortest_path_dag_dp(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig) !Path {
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

fn (g &CsrGraph) bf_relax_primary(ctx &bctx.Context, cfg ShortestPathConfig, mut dist []f64, mut parent_w []f64, mut reached []bool, mut parent []int) !(bool, u64) {
	mut relaxed := u64(0)
	mut last_updated := false
	mut primary_overflow := false
	for pass := 0; pass < g.n_nodes - 1; pass++ {
		check_ctx(ctx)!
		last_updated = false
		if g.has_arc_bufs {
			for u := 0; u < g.n_nodes; u++ {
				if !reached[u] {
					continue
				}
				start := g.offsets.at(u)!
				end := g.offsets.at(u + 1)!
				for e := start; e < end; e++ {
					relaxed++
					check_relax_limit(relaxed, cfg.max_relaxations)!
					v := g.neighbors.at(e)!
					w := g.weights.at(e)!
					if !math.is_finite(w) {
						return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
					}
					nd := dist[u] + w
					if !math.is_finite(nd) {
						primary_overflow = true
						break
					}
					if !reached[v] || nd < dist[v] {
						dist[v] = nd
						parent_w[v] = w
						reached[v] = true
						parent[v] = u
						last_updated = true
					}
				}
				if primary_overflow {
					break
				}
			}
		}
		if primary_overflow || !last_updated {
			break
		}
	}
	return primary_overflow, relaxed
}

fn (g &CsrGraph) bf_certify_primary(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig, primary_overflow bool, dist []f64, parent_w []f64, mut reached []bool, mut parent []int, mut relaxed &u64) !(bool, f64) {
	mut need_fallback := primary_overflow
	mut exact_dt := dist[t]
	if g.has_arc_bufs {
		if primary_overflow {
			g.mark_reachable_bfs(ctx, s, mut reached)!
		} else {
			check_ctx(ctx)!
			cert := g.bf_certify_tree_optimality(ctx, s, t, reached, dist, mut parent,
				parent_w, mut &exact_dt, mut relaxed, cfg.max_relaxations)!
			if cert != 0 {
				need_fallback = true
			}
		}
		if need_fallback {
			g.check_reachable_negative_cycle(ctx, reached, mut relaxed, cfg.max_relaxations)!
		}
	}
	return need_fallback, exact_dt
}

fn (g &CsrGraph) shortest_path_bellman_ford(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig) !Path {
	mut dist := []f64{len: g.n_nodes, init: math.inf(1)}
	mut parent_w := []f64{len: g.n_nodes, init: 0.0}
	mut reached := []bool{len: g.n_nodes, init: false}
	mut parent := []int{len: g.n_nodes, init: -1}
	dist[s] = 0.0
	reached[s] = true
	primary_overflow, primary_relaxed := g.bf_relax_primary(ctx, cfg, mut dist, mut parent_w, mut reached, mut parent) or {
		unsafe {
			dist.free()
			parent_w.free()
			reached.free()
			parent.free()
		}
		return err
	}
	mut relaxed := primary_relaxed
	need_fallback, exact_dt := g.bf_certify_primary(ctx, s, t, cfg, primary_overflow, dist, parent_w, mut reached, mut parent, mut &relaxed) or {
		unsafe {
			dist.free()
			parent_w.free()
			reached.free()
			parent.free()
		}
		return err
	}
	rt := reached[t]
	unsafe {
		dist.free()
		parent_w.free()
	}
	if !rt {
		unsafe {
			reached.free()
			parent.free()
		}
		return build_unreachable_path(g, .bellman_ford, relaxed)
	}
	if need_fallback {
		exact_res := g.bellman_ford_exact_fallback(ctx, s, t, reached, mut &relaxed,
			cfg.max_relaxations) or {
			unsafe {
				reached.free()
				parent.free()
			}
			return err
		}
		unsafe {
			reached.free()
			parent.free()
		}
		return exact_res
	}
	if res := build_reachable_path(g, .bellman_ford, s, t, parent, exact_dt, relaxed) {
		unsafe {
			reached.free()
			parent.free()
		}
		return res
	} else {
		err_code := errors.code_of(err)
		if err_code == err_unreachable && g.has_neg {
			errors.destroy_error(err)
			exact_res := g.bellman_ford_exact_fallback(ctx, s, t, reached, mut &relaxed,
				cfg.max_relaxations) or {
				unsafe {
					reached.free()
					parent.free()
				}
				return err
			}
			unsafe {
				reached.free()
				parent.free()
			}
			return exact_res
		}
		unsafe {
			reached.free()
			parent.free()
		}
		return err
	}
}

fn (g &CsrGraph) bf_partition_reachable(ctx &bctx.Context, reached []bool, mut dfn []int, mut low []int, mut on_stack []bool, mut tarjan_stack []int, mut call_stack []TarjanFrame, mut comp_id []int, mut comp_size []int, mut comp_has_neg []bool) !int {
	n := g.n_nodes
	mut timer := 0
	mut n_comps := 0
	for root := 0; root < n; root++ {
		if !reached[root] || dfn[root] != -1 {
			continue
		}
		check_ctx(ctx)!
		dfn[root] = timer
		low[root] = timer
		timer++
		on_stack[root] = true
		tarjan_stack << root
		rs := g.offsets.at(root)!
		re := g.offsets.at(root + 1)!
		call_stack << TarjanFrame{
			u:        root
			edge_idx: rs
			end_idx:  re
		}
		for call_stack.len > 0 {
			check_ctx(ctx)!
			top_idx := call_stack.len - 1
			u := call_stack[top_idx].u
			e_idx := call_stack[top_idx].edge_idx
			e_end := call_stack[top_idx].end_idx
			if e_idx < e_end {
				call_stack[top_idx].edge_idx = e_idx + 1
				v := g.neighbors.at(e_idx)!
				if !reached[v] {
					continue
				}
				if dfn[v] == -1 {
					dfn[v] = timer
					low[v] = timer
					timer++
					on_stack[v] = true
					tarjan_stack << v
					vs := g.offsets.at(v)!
					ve := g.offsets.at(v + 1)!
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
					mut sz := 0
					for {
						w := tarjan_stack[tarjan_stack.len - 1]
						tarjan_stack.delete_last()
						on_stack[w] = false
						comp_id[w] = cid
						sz++
						if w == u {
							break
						}
					}
					comp_size << sz
					comp_has_neg << false
				}
			}
		}
	}
	return n_comps
}

fn (g &CsrGraph) bf_flag_negative_components(reached []bool, comp_id []int, comp_size []int, mut comp_has_neg []bool) !int {
	n := g.n_nodes
	// Reject reachable negative self-loops immediately and flag non-trivial SCCs with negative intra-SCC edges.
	mut max_neg_scc := 0
	for u := 0; u < n; u++ {
		if !reached[u] {
			continue
		}
		cid := comp_id[u]
		start := g.offsets.at(u)!
		end := g.offsets.at(u + 1)!
		for e := start; e < end; e++ {
			v := g.neighbors.at(e)!
			w := g.weights.at(e)!
			if v == u && w < 0.0 {
				return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
			}
			if comp_id[v] == cid && comp_size[cid] >= 2 && w < 0.0 {
				comp_has_neg[cid] = true
				if comp_size[cid] > max_neg_scc {
					max_neg_scc = comp_size[cid]
				}
			}
		}
	}
	return max_neg_scc
}

fn (g &CsrGraph) bf_check_negative_components(ctx &bctx.Context, comp_id []int, comp_size []int, comp_has_neg []bool, n_comps int, max_neg_scc int, mut relaxed &u64, lim resources.Limit) ! {
	n := g.n_nodes
	// Size exact two-tier expansion workspace strictly to the largest flagged SCC (not n_nodes).
	lo_cells := checked_exp2_cells(max_neg_scc, bf_lo_cap)!
	hi_cells := checked_exp2_cells(max_neg_scc, bf_hi_cap)!
	mut comp_off := []int{len: n_comps + 1, init: 0}
	mut comp_cur := []int{len: n_comps, init: 0}
	mut comp_nodes := []int{len: n, init: 0}
	mut slot_of := []int{len: n, init: -1}
	mut d_lo := []f64{len: lo_cells, init: 0.0}
	mut d_hi := []f64{len: hi_cells, init: 0.0}
	mut d_lo_len := []int{len: max_neg_scc, init: 0}
	mut d_hi_len := []int{len: max_neg_scc, init: 0}
	mut cand_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut cand_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut s_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut s_hi := []f64{len: bf_hi_cap, init: 0.0}
	mut t_lo := []f64{len: bf_lo_cap, init: 0.0}
	mut t_hi := []f64{len: bf_hi_cap, init: 0.0}
	defer {
		unsafe {
			comp_off.free()
			comp_cur.free()
			comp_nodes.free()
			slot_of.free()
			d_lo.free()
			d_hi.free()
			d_lo_len.free()
			d_hi_len.free()
			cand_lo.free()
			cand_hi.free()
			s_lo.free()
			s_hi.free()
			t_lo.free()
			t_hi.free()
		}
	}
	for cid := 0; cid < n_comps; cid++ {
		comp_off[cid + 1] = comp_off[cid] + comp_size[cid]
		comp_cur[cid] = comp_off[cid]
	}
	for u := 0; u < n; u++ {
		cid := comp_id[u]
		if cid >= 0 {
			pos := comp_cur[cid]
			comp_nodes[pos] = u
			comp_cur[cid] = pos + 1
		}
	}

	for cid := 0; cid < n_comps; cid++ {
		if !comp_has_neg[cid] {
			continue
		}
		m_start := comp_off[cid]
		m_end := comp_off[cid + 1]
		m_len := m_end - m_start
		for mi := 0; mi < m_len; mi++ {
			slot_of[comp_nodes[m_start + mi]] = mi
			d_lo_len[mi] = 0
			d_hi_len[mi] = 0
		}
		for pass := 0; pass < m_len; pass++ {
			check_ctx(ctx)!
			mut updated := false
			for mi := 0; mi < m_len; mi++ {
				u := comp_nodes[m_start + mi]
				start := g.offsets.at(u)!
				end := g.offsets.at(u + 1)!
				u_lo_off := mi * bf_lo_cap
				u_hi_off := mi * bf_hi_cap
				for e := start; e < end; e++ {
					v := g.neighbors.at(e)!
					if comp_id[v] != cid {
						continue
					}
					unsafe {
						*relaxed = *relaxed + 1
					}
					check_relax_limit(unsafe { *relaxed }, lim)!
					w := g.weights.at(e)!
					cl, ch := exp2_add_f64(d_lo, u_lo_off, d_lo_len[mi], d_hi, u_hi_off,
						d_hi_len[mi], w, mut cand_lo, mut cand_hi, mut t_lo, mut t_hi)!
					vs := slot_of[v]
					v_lo_off := vs * bf_lo_cap
					v_hi_off := vs * bf_hi_cap
					cmp_res := exp2_cmp(cand_lo, cl, cand_hi, ch, d_lo, v_lo_off, d_lo_len[vs],
						d_hi, v_hi_off, d_hi_len[vs], mut s_lo, mut s_hi, mut t_lo, mut t_hi)!
					if cmp_res < 0 {
						if pass == m_len - 1 {
							return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
						}
						for i := 0; i < cl; i++ {
							d_lo[v_lo_off + i] = cand_lo[i]
						}
						for i := 0; i < ch; i++ {
							d_hi[v_hi_off + i] = cand_hi[i]
						}
						d_lo_len[vs] = cl
						d_hi_len[vs] = ch
						updated = true
					}
				}
			}
			if !updated {
				break
			}
		}
	}
}

fn (g &CsrGraph) bf_seed_exact_repair(ctx &bctx.Context, reached []bool, dist []f64, err_bnd []f64, mut parent []int, parent_w []f64, mut scratch BfExactTreeWorkspace, mut relaxed &u64, lim resources.Limit) !(int, int, int) {
	r_n := scratch.ex_lo_len.len
	mut q_tail := 0
	mut q_len := 0
	for u := 0; u < g.n_nodes; u++ {
		if !reached[u] {
			continue
		}
		if (u & 1023) == 0 {
			check_ctx(ctx)!
		}
		u_idx := scratch.node_to_idx[u]
		if u_idx < 0 {
			return 1, q_tail, q_len
		}
		start := g.offsets.at(u)!
		end := g.offsets.at(u + 1)!
		for e := start; e < end; e++ {
			v := g.neighbors.at(e)!
			w := g.weights.at(e)!
			if !math.is_finite(w) {
				return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
			}
			if v == u && w < 0.0 {
				return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
			}
			if !reached[v] {
				return 1, q_tail, q_len
			}
			v_idx := scratch.node_to_idx[v]
			if v_idx < 0 {
				return 1, q_tail, q_len
			}
			if !scratch.in_q[v_idx] && u == parent[v] && w == parent_w[v] {
				continue
			}
			mut need_exact := scratch.in_q[u_idx] || scratch.in_q[v_idx]
			if !need_exact {
				if math.abs(dist[u]) > 1e307 || math.abs(w) > 1e307 || err_bnd[u] < 0.0
					|| err_bnd[v] < 0.0 {
					need_exact = true
				} else {
					nd := dist[u] + w
					if !math.is_finite(nd) || nd < dist[v] {
						need_exact = true
					} else {
						vv := nd - dist[u]
						e_edge := (dist[u] - (nd - vv)) + (w - vv)
						if !math.is_finite(e_edge) {
							need_exact = true
						} else {
							tot_raw := err_bnd[u] + math.abs(e_edge) + err_bnd[v]
							if tot_raw > 0.0 {
								diff_f64 := nd - dist[v]
								diff_round := 2.220446049250313e-16 * (math.abs(nd) +
									math.abs(dist[v]))
								tot_err := (tot_raw + diff_round) * (1.0 + 1e-12) + 5e-324
								if !math.is_finite(diff_f64) || !math.is_finite(tot_err)
									|| diff_f64 <= tot_err {
									need_exact = true
								}
							}
						}
					}
				}
			}
			if !need_exact {
				continue
			}
			cl, ch := exp2_add_f64(scratch.ex_lo, u_idx * bf_lo_cap, scratch.ex_lo_len[u_idx], scratch.ex_hi,
				u_idx * bf_hi_cap, scratch.ex_hi_len[u_idx], w, mut scratch.cand_lo, mut scratch.cand_hi, mut scratch.t_lo, mut
				scratch.t_hi)!
			v_lo_off := v_idx * bf_lo_cap
			v_hi_off := v_idx * bf_hi_cap
			cmp_res := exp2_cmp(scratch.cand_lo, cl, scratch.cand_hi, ch, scratch.ex_lo, v_lo_off, scratch.ex_lo_len[v_idx],
				scratch.ex_hi, v_hi_off, scratch.ex_hi_len[v_idx], mut scratch.s_lo, mut scratch.s_hi, mut scratch.t_lo, mut scratch.t_hi)!
			if cmp_res < 0 {
				unsafe {
					*relaxed = *relaxed + 1
				}
				check_relax_limit(unsafe { *relaxed }, lim)!
				for i := 0; i < cl; i++ {
					scratch.ex_lo[v_lo_off + i] = scratch.cand_lo[i]
				}
				for i := 0; i < ch; i++ {
					scratch.ex_hi[v_hi_off + i] = scratch.cand_hi[i]
				}
				scratch.ex_lo_len[v_idx] = cl
				scratch.ex_hi_len[v_idx] = ch
				parent[v] = u
				if !scratch.in_q[v_idx] {
					scratch.in_q[v_idx] = true
					scratch.q[q_tail] = v_idx
					q_tail++
					if q_tail == r_n {
						q_tail = 0
					}
					q_len++
				}
			}
		}
	}
	return 0, q_tail, q_len
}

fn (g &CsrGraph) bf_repair_exact_tree(ctx &bctx.Context, order []int, mut parent []int, mut scratch BfExactTreeWorkspace, initial_tail int, initial_len int, mut relaxed &u64, lim resources.Limit) !int {
	r_n := order.len
	mut q_head := 0
	mut q_tail := initial_tail
	mut q_len := initial_len
	// Warm-started FIFO SPFA repair: relax only subgraphs whose exact distance improved.
	for round := 0; round < r_n && q_len > 0; round++ {
		check_ctx(ctx)!
		round_sz := q_len
		for _ in 0 .. round_sz {
			ui := scratch.q[q_head]
			q_head++
			if q_head == r_n {
				q_head = 0
			}
			q_len--
			scratch.in_q[ui] = false
			u := order[ui]
			start := g.offsets.at(u)!
			end := g.offsets.at(u + 1)!
			u_lo_off := ui * bf_lo_cap
			u_hi_off := ui * bf_hi_cap
			for e := start; e < end; e++ {
				unsafe {
					*relaxed = *relaxed + 1
				}
				check_relax_limit(unsafe { *relaxed }, lim)!
				v := g.neighbors.at(e)!
				w := g.weights.at(e)!
				if !math.is_finite(w) {
					return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
				}
				if v == u && w < 0.0 {
					return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
				}
				vs := scratch.node_to_idx[v]
				if vs < 0 {
					return 1
				}
				cl, ch := exp2_add_f64(scratch.ex_lo, u_lo_off, scratch.ex_lo_len[ui], scratch.ex_hi, u_hi_off,
					scratch.ex_hi_len[ui], w, mut scratch.cand_lo, mut scratch.cand_hi, mut scratch.t_lo, mut scratch.t_hi)!
				v_lo_off := vs * bf_lo_cap
				v_hi_off := vs * bf_hi_cap
				cmp_res := exp2_cmp(scratch.cand_lo, cl, scratch.cand_hi, ch, scratch.ex_lo, v_lo_off, scratch.ex_lo_len[vs],
					scratch.ex_hi, v_hi_off, scratch.ex_hi_len[vs], mut scratch.s_lo, mut scratch.s_hi, mut scratch.t_lo, mut scratch.t_hi)!
				if cmp_res < 0 {
					for i := 0; i < cl; i++ {
						scratch.ex_lo[v_lo_off + i] = scratch.cand_lo[i]
					}
					for i := 0; i < ch; i++ {
						scratch.ex_hi[v_hi_off + i] = scratch.cand_hi[i]
					}
					scratch.ex_lo_len[vs] = cl
					scratch.ex_hi_len[vs] = ch
					parent[v] = u
					if !scratch.in_q[vs] {
						scratch.in_q[vs] = true
						scratch.q[q_tail] = vs
						q_tail++
						if q_tail == r_n {
							q_tail = 0
						}
						q_len++
					}
				}
			}
		}
	}
	if q_len > 0 {
		return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
	}
	return 0
}

fn bf_bound_tree(s int, reached []bool, dist []f64, parent []int, parent_w []f64, mut state []u8, mut order []int, mut stack []int, mut err_bnd []f64) !(int, bool) {
	n := reached.len
	mut has_ambiguous := false
	state[s] = 2
	order << s
	err_bnd[s] = 0.0
	for v := 0; v < n; v++ {
		if !reached[v] || state[v] == 2 {
			continue
		}
		mut cur := v
		for state[cur] == 0 {
			state[cur] = 1
			stack << cur
			p := parent[cur]
			if p < 0 || p >= n || !reached[p] {
				return 1, false
			}
			cur = p
		}
		if state[cur] == 1 {
			return 1, false
		}
		for stack.len > 0 {
			node := stack[stack.len - 1]
			stack.delete_last()
			state[node] = 2
			order << node
			p := parent[node]
			w := parent_w[node]
			if !math.is_finite(w) {
				return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
			}
			if !math.is_finite(dist[p]) || !math.is_finite(dist[node]) {
				return 1, false
			}
			if err_bnd[p] < 0.0 || math.abs(dist[p]) > 1e307 || math.abs(w) > 1e307 {
				err_bnd[node] = -1.0
				has_ambiguous = true
				continue
			}
			nd := dist[p] + w
			if !math.is_finite(nd) {
				err_bnd[node] = -1.0
				has_ambiguous = true
				continue
			}
			vv := nd - dist[p]
			e_sum := (dist[p] - (nd - vv)) + (w - vv)
			if !math.is_finite(e_sum) {
				err_bnd[node] = -1.0
				has_ambiguous = true
				continue
			}
			d_diff := dist[node] - nd
			v2 := d_diff - dist[node]
			e_diff := (dist[node] - (d_diff - v2)) + (-nd - v2)
			if !math.is_finite(d_diff) || !math.is_finite(e_diff) {
				err_bnd[node] = -1.0
				has_ambiguous = true
				continue
			}
			mut raw := err_bnd[p] + math.abs(e_sum) + math.abs(d_diff) + math.abs(e_diff)
			if raw > 0.0 {
				raw = raw * (1.0 + 1e-12) + 5e-324
			}
			if !math.is_finite(raw) {
				err_bnd[node] = -1.0
				has_ambiguous = true
				continue
			}
			err_bnd[node] = raw
		}
	}
	return 0, has_ambiguous
}

fn (g &CsrGraph) bf_check_tree_edge_bounds(ctx &bctx.Context, reached []bool, dist []f64, parent []int, parent_w []f64, err_bnd []f64) !(int, bool) {
	n := g.n_nodes
	mut has_ambiguous := false
	for u := 0; u < n; u++ {
		if !reached[u] {
			continue
		}
		if (u & 1023) == 0 {
			check_ctx(ctx)!
		}
		start := g.offsets.at(u)!
		end := g.offsets.at(u + 1)!
		for e := start; e < end; e++ {
			v := g.neighbors.at(e)!
			w := g.weights.at(e)!
			if !math.is_finite(w) {
				return errors.new_literal(err_overflow, .invalid_input, 'shortest path cost overflow')
			}
			if v == u && w < 0.0 {
				return errors.new_literal(err_negative_cycle, .conflict, 'source-reachable negative weight cycle detected')
			}
			if !reached[v] {
				return 1, false
			}
			if u == parent[v] && w == parent_w[v] {
				continue
			}
			if math.abs(dist[u]) > 1e307 || math.abs(w) > 1e307 {
				has_ambiguous = true
				break
			}
			nd := dist[u] + w
			if !math.is_finite(nd) || nd < dist[v] {
				has_ambiguous = true
				break
			}
			vv := nd - dist[u]
			e_edge := (dist[u] - (nd - vv)) + (w - vv)
			if !math.is_finite(e_edge) {
				has_ambiguous = true
				break
			}
			tot_raw := err_bnd[u] + math.abs(e_edge) + err_bnd[v]
			if tot_raw == 0.0 {
				continue
			}
			diff_f64 := nd - dist[v]
			diff_round := 2.220446049250313e-16 * (math.abs(nd) + math.abs(dist[v]))
			tot_err := (tot_raw + diff_round) * (1.0 + 1e-12) + 5e-324
			if !math.is_finite(diff_f64) || !math.is_finite(tot_err) || diff_f64 <= tot_err {
				has_ambiguous = true
				break
			}
		}
		if has_ambiguous {
			break
		}
	}
	return 0, has_ambiguous
}
