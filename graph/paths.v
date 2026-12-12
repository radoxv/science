module graph

import base.context as bctx
import base.errors
import base.resources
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
	_ = index
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized path')
	}
	if !p.reachable {
		return errors.new_literal(err_unreachable, .not_found, 'target vertex is unreachable')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// copy_nodes_into copies vertex indices along a reachable path into `dst` (error-atomic).
pub fn (p &Path) copy_nodes_into(mut dst []int) !int {
	_ = dst
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized path')
	}
	if !p.reachable {
		return errors.new_literal(err_unreachable, .not_found, 'target vertex is unreachable')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// destroy releases owned path storage idempotently.
pub fn (mut p Path) destroy() {
	if p.has_buf {
		p.nodes_buf.destroy()
	}
	p = Path{}
}

// shortest_path computes a shortest path from `source` to `target` using `cfg`,
// rejecting cross-graph NodeIds, negative weights in Dijkstra, source-reachable
// negative cycles in Bellman-Ford (disconnected unreachable negative cycles do not
// invalidate a valid source->target path), and cycles in DAG DP. Checks cooperative `ctx`.
pub fn (g &CsrGraph) shortest_path(ctx &bctx.Context, source NodeId, target NodeId, cfg ShortestPathConfig) !Path {
	_ = ctx
	_ = source
	_ = target
	cfg.validate()!
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}
