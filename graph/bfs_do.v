module graph

import base.context as bctx
import base.errors
import base.resources
import memory

// BfsDirectionConfig configures Beamer direction-optimizing BFS switching thresholds
// and explicit edge-inspection budget:
// - Switches from top-down to bottom-up when the frontier is strictly growing and
//   `frontier_edges > unvisited_edges / alpha` (equivalently `m_f > m_u / alpha`).
// - Switches from bottom-up back to top-down when the frontier is non-growing and
//   `frontier_nodes * beta < node_count` (equivalently `n_f < n / beta`).
// - `max_relaxations` strictly caps total traversal edges inspected across both
//   top-down (outgoing) and bottom-up (incoming) phases (`.unset` fails closed;
//   excludes optional one-time O(V+E) lazy reverse-index construction on directed
//   graphs without a pre-built `ReverseIndex`).
// Zero value fails closed.
pub struct BfsDirectionConfig {
pub:
	alpha           int
	beta            int
	max_relaxations resources.Limit
}

// validate verifies that `alpha > 0`, `beta > 0`, and `max_relaxations` is explicitly set.
pub fn (c BfsDirectionConfig) validate() ! {
	if c.alpha <= 0 || c.beta <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs direction alpha and beta must be positive')
	}
	c.max_relaxations.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset max_relaxations limit')
	}
}

// strict_direction_optimizing_bfs_config returns a validated Beamer direction-optimizing
// BFS preset (`alpha = 14`, `beta = 24`, unlimited edge inspections).
pub fn strict_direction_optimizing_bfs_config() BfsDirectionConfig {
	return BfsDirectionConfig{
		alpha:           14
		beta:            24
		max_relaxations: resources.unlimited_limit()
	}
}

// BfsReport summarizes an all-vertices direction-optimizing BFS traversal.
pub struct BfsReport {
pub:
	reached_count    int
	inspected_edges  u64
	top_down_levels  int
	bottom_up_levels int
}

// ReverseIndex owns an immutable incoming-adjacency CSR index bound to a specific
// `CsrGraph` (`graph_id` and `version`), enabling amortized bottom-up BFS across
// multiple queries on directed graphs without rebuilding incoming edges per query.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct ReverseIndex {
mut:
	gid          u64
	ver          u64
	n_nodes      int
	n_arcs       int
	offsets      memory.Buffer[int]
	neighbors    memory.Buffer[i32]
	has_arc_bufs bool
	initialized  bool
}

// is_valid reports whether r holds a live initialized ReverseIndex.
pub fn (r &ReverseIndex) is_valid() bool {
	return r.initialized && r.gid != 0 && r.n_nodes > 0
}

// graph_id returns the owning CsrGraph identifier (0 if uninitialized).
pub fn (r &ReverseIndex) graph_id() u64 {
	return if r.is_valid() { r.gid } else { 0 }
}

// version returns the owning CsrGraph structural version (0 if uninitialized).
pub fn (r &ReverseIndex) version() u64 {
	return if r.is_valid() { r.ver } else { 0 }
}

// node_count returns the vertex count indexed by r (0 if uninitialized).
pub fn (r &ReverseIndex) node_count() int {
	return if r.is_valid() { r.n_nodes } else { 0 }
}

// in_degree returns the number of incoming adjacency entries for `node`.
pub fn (r &ReverseIndex) in_degree(node NodeId) !int {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized reverse index')
	}
	if !node.is_valid() {
		return errors.new_literal(err_invalid_node, .invalid_input, 'invalid node id')
	}
	if node.gid != r.gid {
		return errors.new_literal(err_cross_graph_node, .conflict, 'node id belongs to a different graph')
	}
	if node.idx >= r.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node index out of bounds')
	}
	start := r.offsets.at(node.idx)!
	end := r.offsets.at(node.idx + 1)!
	return end - start
}

// destroy releases all buffers owned by r idempotently.
pub fn (mut r ReverseIndex) destroy() {
	r.offsets.destroy()
	if r.has_arc_bufs {
		r.neighbors.destroy()
	}
	r = ReverseIndex{}
}

// build_reverse_index constructs a reusable incoming-adjacency `ReverseIndex` for g
// in O(V + E) time and space, storing incoming neighbors in ascending vertex order.
// Checks cooperative `ctx`. On undirected graphs, bottom-up BFS already reuses g's
// forward CSR directly without requiring a ReverseIndex.
pub fn (g &CsrGraph) build_reverse_index(ctx &bctx.Context) !ReverseIndex {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	check_ctx(ctx)!
	if u64(g.n_nodes) > u64(max_i32) {
		return errors.new_literal(err_overflow, .invalid_input, 'node count exceeds i32 reverse index range')
	}
	n := g.n_nodes
	mut rev := ReverseIndex{
		gid:          g.gid
		ver:          g.ver
		n_nodes:      n
		n_arcs:       g.n_arcs
		has_arc_bufs: g.has_arc_bufs && g.n_arcs > 0
		initialized:  true
	}
	mut ok := false
	defer {
		if !ok {
			rev.destroy()
		}
	}
	rev.offsets = alloc_buf[int](n + 1)!
	if !rev.has_arc_bufs {
		ok = true
		return rev
	}
	rev.neighbors = alloc_buf[i32](g.n_arcs)!

	off_v := g.offsets.as_view()!
	nbr_v := g.neighbors.as_view()!
	offp := unsafe { &int(off_v.raw_ptr()) }
	nbrp := unsafe { &int(nbr_v.raw_ptr()) }

	mut roff_mv := rev.offsets.as_mut_view()!
	mut rnbr_mv := rev.neighbors.as_mut_view()!
	mut roffp := unsafe { &int(roff_mv.raw_mut_ptr()) }
	mut rnbrp := unsafe { &i32(rnbr_mv.raw_mut_ptr()) }

	for e := 0; e < g.n_arcs; e++ {
		if (e & 4095) == 0 {
			check_ctx(ctx)!
		}
		v := unsafe { nbrp[e] }
		unsafe {
			roffp[v + 1]++
		}
	}
	for i := 1; i <= n; i++ {
		unsafe {
			roffp[i] += roffp[i - 1]
		}
	}
	mut cursor_buf := alloc_buf[int](n)!
	defer {
		cursor_buf.destroy()
	}
	mut cur_mv := cursor_buf.as_mut_view()!
	mut curp := unsafe { &int(cur_mv.raw_mut_ptr()) }
	for i := 0; i < n; i++ {
		unsafe {
			curp[i] = roffp[i]
		}
	}
	mut scatter_count := u64(0)
	for u := 0; u < n; u++ {
		if (u & 255) == 0 {
			check_ctx(ctx)!
		}
		start := unsafe { offp[u] }
		end := unsafe { offp[u + 1] }
		u_i32 := i32(u)
		for k := start; k < end; k++ {
			scatter_count++
			if (scatter_count & 4095) == 0 {
				check_ctx(ctx)!
			}
			v := unsafe { nbrp[k] }
			pos := unsafe { curp[v] }
			unsafe {
				curp[v] = pos + 1
				rnbrp[pos] = u_i32
			}
		}
	}
	ok = true
	return rev
}

fn (g &CsrGraph) validate_reverse_index(rev &ReverseIndex) ! {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	if !rev.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized reverse index')
	}
	if rev.gid != g.gid || rev.ver != g.ver {
		return errors.new_literal(err_cross_graph_node, .conflict, 'reverse index belongs to a different graph')
	}
}

@[inline]
fn ctz64(v u64) int {
	mut x := v
	mut n := 0
	if (x & u64(0xffffffff)) == 0 {
		n += 32
		x >>= 32
	}
	if (x & u64(0xffff)) == 0 {
		n += 16
		x >>= 16
	}
	if (x & u64(0xff)) == 0 {
		n += 8
		x >>= 8
	}
	if (x & u64(0xf)) == 0 {
		n += 4
		x >>= 4
	}
	if (x & u64(0x3)) == 0 {
		n += 2
		x >>= 2
	}
	if (x & u64(0x1)) == 0 {
		n += 1
	}
	return n
}

@[inline]
fn next_inspected_edge(cur u64, has_lim bool, relax_lim u64) !u64 {
	if has_lim && cur >= relax_lim {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_relaxations limit exceeded')
	}
	if cur == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'bfs inspected edge counter overflow')
	}
	return cur + 1
}

fn (g &CsrGraph) run_direction_optimizing_bfs(ctx &bctx.Context, s int, target int, cfg BfsDirectionConfig, rev_opt &ReverseIndex, mut dist_out []int, mut parent_out []int, track_parent bool) !BfsReport {
	n := g.n_nodes
	for i := 0; i < n; i++ {
		dist_out[i] = -1
	}
	if track_parent {
		for i := 0; i < n; i++ {
			parent_out[i] = -1
		}
	}
	dist_out[s] = 0
	if target >= 0 && s == target {
		return BfsReport{
			reached_count:    1
			inspected_edges:  0
			top_down_levels:  0
			bottom_up_levels: 0
		}
	}
	if !g.has_arc_bufs || g.n_arcs == 0 {
		return BfsReport{
			reached_count:    1
			inspected_edges:  0
			top_down_levels:  1
			bottom_up_levels: 0
		}
	}

	mut cur_buf := memory.Buffer[int]{}
	mut next_buf := memory.Buffer[int]{}
	mut cur_bm := memory.Buffer[u64]{}
	mut next_bm := memory.Buffer[u64]{}
	mut unvis_bm := memory.Buffer[u64]{}
	mut tmp_rev := ReverseIndex{}
	defer {
		cur_buf.destroy()
		next_buf.destroy()
		cur_bm.destroy()
		next_bm.destroy()
		unvis_bm.destroy()
		tmp_rev.destroy()
	}
	cur_buf = alloc_buf[int](n)!
	next_buf = alloc_buf[int](n)!

	off_v := g.offsets.as_view()!
	nbr_v := g.neighbors.as_view()!
	offp := unsafe { &int(off_v.raw_ptr()) }
	nbrp := unsafe { &int(nbr_v.raw_ptr()) }

	mut cur_mv := cur_buf.as_mut_view()!
	mut next_mv := next_buf.as_mut_view()!
	mut cur_cl := unsafe { &int(cur_mv.raw_mut_ptr()) }
	mut cur_nl := unsafe { &int(next_mv.raw_mut_ptr()) }
	mut dp := unsafe { &int(dist_out.data) }
	mut parp := if track_parent { unsafe { &int(parent_out.data) } } else { unsafe { &int(nil) } }

	mut cur_cbm := unsafe { &u64(nil) }
	mut cur_nbm := unsafe { &u64(nil) }
	mut ubm := unsafe { &u64(nil) }
	mut roffp := unsafe { &int(nil) }
	mut rnbr_int := unsafe { &int(nil) }
	mut rnbr_i32 := unsafe { &i32(nil) }
	mut bm_init := false
	mut rev_ready := false

	if rev_opt != unsafe { nil } {
		if rev_opt.has_arc_bufs {
			rov := rev_opt.offsets.as_view()!
			rnv := rev_opt.neighbors.as_view()!
			roffp = unsafe { &int(rov.raw_ptr()) }
			rnbr_i32 = unsafe { &i32(rnv.raw_ptr()) }
			rev_ready = true
		}
	} else if g.dir == .undirected {
		roffp = offp
		rnbr_int = nbrp
		rev_ready = true
	}

	n_words := int((u64(n) + 63) / 64)
	unsafe {
		cur_cl[0] = s
	}
	mut cur_len := 1
	mut mf := i64(unsafe { offp[s + 1] - offp[s] })
	mut mu := i64(g.n_arcs) - mf
	mut reached := 1
	mut inspected := u64(0)
	mut dist_val := 0
	mut is_bu := false
	mut td_levels := 0
	mut bu_levels := 0
	mut cur_in_bm := false
	mut prev_nf := 0
	has_lim := cfg.max_relaxations.kind() == .finite
	relax_lim := cfg.max_relaxations.value()
	alpha_i64 := i64(cfg.alpha)
	bu_to_td_thresh := (n - 1) / cfg.beta

	for cur_len > 0 {
		check_ctx(ctx)!
		if !is_bu {
			// Overflow-free check for `mf * alpha > mu` while frontier is strictly growing (Beamer SC'12).
			// Works identically when `mu == 0` (e.g., directed graphs whose remaining unvisited nodes are sinks).
			if mf > mu / alpha_i64 && cur_len > prev_nf {
				if !rev_ready {
					tmp_rev = g.build_reverse_index(ctx)!
					if tmp_rev.has_arc_bufs {
						rov := tmp_rev.offsets.as_view()!
						rnv := tmp_rev.neighbors.as_view()!
						roffp = unsafe { &int(rov.raw_ptr()) }
						rnbr_i32 = unsafe { &i32(rnv.raw_ptr()) }
						rev_ready = true
					}
				}
				if rev_ready {
					is_bu = true
					if !bm_init {
						cur_bm = alloc_buf[u64](n_words)!
						next_bm = alloc_buf[u64](n_words)!
						unvis_bm = alloc_buf[u64](n_words)!
						mut cmv := cur_bm.as_mut_view()!
						mut nmv := next_bm.as_mut_view()!
						mut umv := unvis_bm.as_mut_view()!
						cur_cbm = unsafe { &u64(cmv.raw_mut_ptr()) }
						cur_nbm = unsafe { &u64(nmv.raw_mut_ptr()) }
						ubm = unsafe { &u64(umv.raw_mut_ptr()) }
						for i := 0; i < n; i++ {
							if unsafe { dp[i] } == -1 {
								unsafe {
									ubm[i >> 6] |= u64(1) << u64(i & 63)
								}
							}
						}
						bm_init = true
					} else {
						for w := 0; w < n_words; w++ {
							unsafe {
								cur_cbm[w] = 0
							}
						}
					}
					for i := 0; i < cur_len; i++ {
						u := unsafe { cur_cl[i] }
						unsafe {
							cur_cbm[u >> 6] |= u64(1) << u64(u & 63)
						}
					}
					cur_in_bm = true
				}
			}
		} else {
			// Overflow-free check for `cur_len * beta < n` while frontier is non-growing.
			if cur_len <= bu_to_td_thresh && cur_len <= prev_nf {
				is_bu = false
				if cur_in_bm {
					mut cnt := 0
					for w := 0; w < n_words; w++ {
						mut word := unsafe { cur_cbm[w] }
						base := w * 64
						for word != 0 {
							tz := ctz64(word)
							unsafe {
								cur_cl[cnt] = base + tz
							}
							cnt++
							word &= word - 1
						}
					}
					cur_len = cnt
					cur_in_bm = false
				}
			}
		}

		next_dist := dist_val + 1
		prev_nf = cur_len
		mut next_len := 0
		mut next_mf := i64(0)
		mut found_target := false

		if !is_bu {
			td_levels++
			for i := 0; i < cur_len; i++ {
				if (i & 255) == 0 {
					check_ctx(ctx)!
				}
				u := unsafe { cur_cl[i] }
				start := unsafe { offp[u] }
				end := unsafe { offp[u + 1] }
				for e := start; e < end; e++ {
					inspected = next_inspected_edge(inspected, has_lim, relax_lim)!
					if (inspected & 4095) == 0 {
						check_ctx(ctx)!
					}
					v := unsafe { nbrp[e] }
					if unsafe { dp[v] } == -1 {
						unsafe {
							dp[v] = next_dist
							cur_nl[next_len] = v
						}
						if track_parent {
							unsafe {
								parp[v] = u
							}
						}
						if bm_init {
							unsafe {
								ubm[v >> 6] &= ~(u64(1) << u64(v & 63))
							}
						}
						next_len++
						if target >= 0 && v == target {
							found_target = true
							break
						}
						deg_v := i64(unsafe { offp[v + 1] - offp[v] })
						next_mf += deg_v
						mu -= deg_v
					}
				}
				if found_target {
					break
				}
			}
			tmp_p := cur_cl
			cur_cl = cur_nl
			cur_nl = tmp_p
			cur_in_bm = false
		} else {
			bu_levels++
			use_i32 := rnbr_i32 != unsafe { nil }
			// For single-pair queries, probe target first so we terminate immediately
			// when target is adjacent to the current frontier (deterministic min-index u).
			if target >= 0 && unsafe { dp[target] } == -1 {
				t_start := unsafe { roffp[target] }
				t_end := unsafe { roffp[target + 1] }
				for e := t_start; e < t_end; e++ {
					inspected = next_inspected_edge(inspected, has_lim, relax_lim)!
					if (inspected & 4095) == 0 {
						check_ctx(ctx)!
					}
					u := if use_i32 { int(unsafe { rnbr_i32[e] }) } else { unsafe { rnbr_int[e] } }
					if (unsafe { cur_cbm[u >> 6] } & (u64(1) << u64(u & 63))) != 0 {
						unsafe {
							dp[target] = next_dist
						}
						if track_parent {
							unsafe {
								parp[target] = u
							}
						}
						reached++
						found_target = true
						break
					}
				}
				if found_target {
					break
				}
			}

			for w := 0; w < n_words; w++ {
				unsafe {
					cur_nbm[w] = 0
				}
			}
			for w := 0; w < n_words; w++ {
				if (w & 63) == 0 {
					check_ctx(ctx)!
				}
				mut uword := unsafe { ubm[w] }
				if uword == 0 {
					continue
				}
				base := w * 64
				mut found_mask := u64(0)
				if use_i32 {
					for uword != 0 {
						tz := ctz64(uword)
						bit := u64(1) << u64(tz)
						uword &= uword - 1
						v := base + tz
						if v == target {
							continue
						}
						start := unsafe { roffp[v] }
						end := unsafe { roffp[v + 1] }
						for e := start; e < end; e++ {
							inspected = next_inspected_edge(inspected, has_lim, relax_lim)!
							if (inspected & 4095) == 0 {
								check_ctx(ctx)!
							}
							u := int(unsafe { rnbr_i32[e] })
							if (unsafe { cur_cbm[u >> 6] } & (u64(1) << u64(u & 63))) != 0 {
								unsafe {
									dp[v] = next_dist
								}
								if track_parent {
									unsafe {
										parp[v] = u
									}
								}
								found_mask |= bit
								next_len++
								deg_v := i64(unsafe { offp[v + 1] - offp[v] })
								next_mf += deg_v
								mu -= deg_v
								break
							}
						}
					}
				} else {
					for uword != 0 {
						tz := ctz64(uword)
						bit := u64(1) << u64(tz)
						uword &= uword - 1
						v := base + tz
						if v == target {
							continue
						}
						start := unsafe { roffp[v] }
						end := unsafe { roffp[v + 1] }
						for e := start; e < end; e++ {
							inspected = next_inspected_edge(inspected, has_lim, relax_lim)!
							if (inspected & 4095) == 0 {
								check_ctx(ctx)!
							}
							u := unsafe { rnbr_int[e] }
							if (unsafe { cur_cbm[u >> 6] } & (u64(1) << u64(u & 63))) != 0 {
								unsafe {
									dp[v] = next_dist
								}
								if track_parent {
									unsafe {
										parp[v] = u
									}
								}
								found_mask |= bit
								next_len++
								deg_v := i64(unsafe { offp[v + 1] - offp[v] })
								next_mf += deg_v
								mu -= deg_v
								break
							}
						}
					}
				}
				if found_mask != 0 {
					unsafe {
						cur_nbm[w] = found_mask
						ubm[w] &= ~found_mask
					}
				}
			}
			tmp_bm := cur_cbm
			cur_cbm = cur_nbm
			cur_nbm = tmp_bm
			cur_in_bm = true
		}

		reached += next_len
		if found_target {
			break
		}
		cur_len = next_len
		mf = next_mf
		dist_val = next_dist
	}
	check_ctx(ctx)!
	return BfsReport{
		reached_count:    reached
		inspected_edges:  inspected
		top_down_levels:  td_levels
		bottom_up_levels: bu_levels
	}
}

// bfs_distances_direction_optimizing_into runs Beamer direction-optimizing BFS from
// `source`, writing exact unweighted hop distances (`-1` if unreachable) into `dst`
// error-atomically. On undirected graphs, bottom-up steps reuse g's forward CSR with
// zero extra preprocessing; on directed graphs, a temporary reverse adjacency index
// is built lazily only if the bottom-up switch condition triggers (use
// `bfs_distances_direction_optimizing_with_reverse_into` to amortize across queries).
pub fn (g &CsrGraph) bfs_distances_direction_optimizing_into(ctx &bctx.Context, source NodeId, mut dst []int, cfg BfsDirectionConfig) !BfsReport {
	cfg.validate()!
	s := g.validate_node(source)!
	check_ctx(ctx)!
	if dst.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice length must equal node_count')
	}
	// vlint:allow(mem-into-direct-alloc): Traversal may cancel or exceed the relaxation budget after writing distances; this API has no scratch parameter.
	mut tmp_dist := []int{len: g.n_nodes, init: -1}
	mut empty_parent := []int{}
	defer {
		unsafe {
			tmp_dist.free()
			empty_parent.free()
		}
	}
	rep := g.run_direction_optimizing_bfs(ctx, s, -1, cfg, unsafe { nil }, mut tmp_dist, mut
		empty_parent, false)!
	for i := 0; i < g.n_nodes; i++ {
		dst[i] = tmp_dist[i]
	}
	return rep
}

// bfs_distances_direction_optimizing_with_reverse_into runs Beamer direction-optimizing
// BFS using a caller-owned `ReverseIndex` built from the same `CsrGraph`, eliminating
// per-query reverse-CSR construction on directed graphs. Error-atomic on `dst`.
pub fn (g &CsrGraph) bfs_distances_direction_optimizing_with_reverse_into(ctx &bctx.Context, source NodeId, rev &ReverseIndex, mut dst []int, cfg BfsDirectionConfig) !BfsReport {
	cfg.validate()!
	g.validate_reverse_index(rev)!
	s := g.validate_node(source)!
	check_ctx(ctx)!
	if dst.len != g.n_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'destination slice length must equal node_count')
	}
	// vlint:allow(mem-into-direct-alloc): The immutable reverse index cannot hold mutable distances; stage them until the fallible traversal completes.
	mut tmp_dist := []int{len: g.n_nodes, init: -1}
	mut empty_parent := []int{}
	defer {
		unsafe {
			tmp_dist.free()
			empty_parent.free()
		}
	}
	rep := g.run_direction_optimizing_bfs(ctx, s, -1, cfg, rev, mut tmp_dist, mut empty_parent,
		false)!
	for i := 0; i < g.n_nodes; i++ {
		dst[i] = tmp_dist[i]
	}
	return rep
}

fn (g &CsrGraph) shortest_path_bfs_direction_optimizing(ctx &bctx.Context, s int, t int, cfg ShortestPathConfig, rev_opt &ReverseIndex) !Path {
	alpha := cfg.bfs_alpha or {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_direction_optimizing requires explicit bfs_alpha')
	}
	beta := cfg.bfs_beta or {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'bfs_direction_optimizing requires explicit bfs_beta')
	}
	dcfg := BfsDirectionConfig{
		alpha:           alpha
		beta:            beta
		max_relaxations: cfg.max_relaxations
	}
	dcfg.validate()!
	mut dist := []int{len: g.n_nodes, init: -1}
	mut parent := []int{len: g.n_nodes, init: -1}
	defer {
		unsafe {
			dist.free()
			parent.free()
		}
	}
	rep := g.run_direction_optimizing_bfs(ctx, s, t, dcfg, rev_opt, mut dist, mut parent,
		true)!
	dt := dist[t]
	if dt == -1 {
		return build_unreachable_path(g, .bfs_direction_optimizing, rep.inspected_edges)
	}
	return build_reachable_path(g, .bfs_direction_optimizing, s, t, parent, f64(dt), rep.inspected_edges)
}

// shortest_path_with_reverse runs `shortest_path` using a validated caller-owned
// `ReverseIndex` bound to g. For `.bfs_direction_optimizing` on directed graphs,
// reuses `rev` directly without rebuilding incoming adjacency; for other algorithms,
// delegates to `shortest_path`.
pub fn (g &CsrGraph) shortest_path_with_reverse(ctx &bctx.Context, source NodeId, target NodeId, rev &ReverseIndex, cfg ShortestPathConfig) !Path {
	cfg.validate()!
	g.validate_reverse_index(rev)!
	s := g.validate_node(source)!
	t := g.validate_node(target)!
	check_ctx(ctx)!
	if cfg.algorithm == .bfs_direction_optimizing {
		return g.shortest_path_bfs_direction_optimizing(ctx, s, t, cfg, rev)
	}
	return g.shortest_path(ctx, source, target, cfg)
}
