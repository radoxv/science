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
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized matching')
	}
	if !node.is_valid() {
		return errors.new_literal(err_invalid_node, .invalid_input, 'invalid node id')
	}
	if node.gid != m.gid {
		return errors.new_literal(err_cross_graph_node, .conflict, 'node id belongs to a different graph')
	}
	if node.idx >= m.n_nodes {
		return errors.new_literal(err_invalid_node, .invalid_input, 'node index out of bounds')
	}
	p := m.partner_buf.at(node.idx)!
	if p < 0 {
		return NodeId{}, false
	}
	return NodeId{
		gid:   m.gid
		idx:   p
		valid: true
	}, true
}

// is_matched reports whether `node` has a matched partner in m.
pub fn (m &Matching) is_matched(node NodeId) !bool {
	_, matched := m.partner_of(node)!
	return matched
}

// destroy releases owned matching storage idempotently.
pub fn (mut m Matching) destroy() {
	m.partner_buf.destroy()
	m = Matching{}
}

struct HkFrame {
mut:
	u        int
	edge_idx int
	end_idx  int
	from_v   int
}

// bipartite_matching requires an `.undirected` CsrGraph (failing closed with
// `err_undirected_required` on directed graphs), verifies bipartiteness via 2-coloring
// (failing closed with `err_not_bipartite` on odd cycles or self-loops), and computes
// a maximum-cardinality matching via Hopcroft-Karp while checking cooperative `ctx`.
pub fn (g &CsrGraph) bipartite_matching(ctx &bctx.Context) !Matching {
	if !g.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized graph')
	}
	if g.dir != .undirected {
		return errors.new_literal(err_undirected_required, .invalid_input, 'bipartite_matching requires an undirected graph')
	}
	check_ctx(ctx)!
	if g.has_loops {
		return errors.new_literal(err_not_bipartite, .conflict, 'self-loop graph is not bipartite')
	}

	n := g.n_nodes
	mut partner_buf := memory.buffer[int](n) or { return translate_mem_err(err) }

	if !g.has_arc_bufs {
		partner_buf.fill(-1) or {
			partner_buf.destroy()
			return err
		}
		return Matching{
			gid:         g.gid
			n_nodes:     n
			match_size:  0
			partner_buf: partner_buf
			initialized: true
		}
	}

	mut color := []int{len: n, init: -1}
	mut bfs_q := []int{cap: n}
	for start := 0; start < n; start++ {
		if color[start] != -1 {
			continue
		}
		check_ctx(ctx) or {
			partner_buf.destroy()
			unsafe {
				color.free()
				bfs_q.free()
			}
			return err
		}
		color[start] = 0
		bfs_q.clear()
		bfs_q << start
		mut head := 0
		for head < bfs_q.len {
			u := bfs_q[head]
			head++
			s := g.offsets.at(u) or {
				partner_buf.destroy()
				unsafe {
					color.free()
					bfs_q.free()
				}
				return err
			}
			e := g.offsets.at(u + 1) or {
				partner_buf.destroy()
				unsafe {
					color.free()
					bfs_q.free()
				}
				return err
			}
			for idx := s; idx < e; idx++ {
				v := g.neighbors.at(idx) or {
					partner_buf.destroy()
					unsafe {
						color.free()
						bfs_q.free()
					}
					return err
				}
				if color[v] == -1 {
					color[v] = 1 - color[u]
					bfs_q << v
				} else if color[v] == color[u] {
					partner_buf.destroy()
					unsafe {
						color.free()
						bfs_q.free()
					}
					return errors.new_literal(err_not_bipartite, .conflict, 'odd cycle detected; graph is not bipartite')
				}
			}
		}
	}
	unsafe { bfs_q.free() }

	mut pair := []int{len: n, init: -1}
	mut dist := []int{len: n, init: -1}
	mut q := []int{cap: n}
	mut stk := []HkFrame{cap: n}

	mut match_size := 0
	for {
		check_ctx(ctx) or {
			partner_buf.destroy()
			unsafe {
				color.free()
				pair.free()
				dist.free()
				q.free()
				stk.free()
			}
			return err
		}
		q.clear()
		for u := 0; u < n; u++ {
			if color[u] == 0 && pair[u] == -1 {
				dist[u] = 0
				q << u
			} else {
				dist[u] = -1
			}
		}
		mut found_augmenting := false
		mut head := 0
		for head < q.len {
			u := q[head]
			head++
			s := g.offsets.at(u) or {
				partner_buf.destroy()
				unsafe {
					color.free()
					pair.free()
					dist.free()
					q.free()
					stk.free()
				}
				return err
			}
			e := g.offsets.at(u + 1) or {
				partner_buf.destroy()
				unsafe {
					color.free()
					pair.free()
					dist.free()
					q.free()
					stk.free()
				}
				return err
			}
			for idx := s; idx < e; idx++ {
				v := g.neighbors.at(idx) or {
					partner_buf.destroy()
					unsafe {
						color.free()
						pair.free()
						dist.free()
						q.free()
						stk.free()
					}
					return err
				}
				pu := pair[v]
				if pu == -1 {
					found_augmenting = true
				} else if dist[pu] == -1 {
					dist[pu] = dist[u] + 1
					q << pu
				}
			}
		}
		if !found_augmenting {
			break
		}

		for start_u := 0; start_u < n; start_u++ {
			if color[start_u] != 0 || pair[start_u] != -1 {
				continue
			}
			check_ctx(ctx) or {
				partner_buf.destroy()
				unsafe {
					color.free()
					pair.free()
					dist.free()
					q.free()
					stk.free()
				}
				return err
			}
			stk.clear()
			stk << HkFrame{
				u:        start_u
				edge_idx: g.offsets.at(start_u) or {
					partner_buf.destroy()
					unsafe {
						color.free()
						pair.free()
						dist.free()
						q.free()
						stk.free()
					}
					return err
				}
				end_idx:  g.offsets.at(start_u + 1) or {
					partner_buf.destroy()
					unsafe {
						color.free()
						pair.free()
						dist.free()
						q.free()
						stk.free()
					}
					return err
				}
				from_v:   -1
			}
			mut augmented := false
			for stk.len > 0 && !augmented {
				top_idx := stk.len - 1
				u := stk[top_idx].u
				e_idx := stk[top_idx].edge_idx
				e_end := stk[top_idx].end_idx
				if e_idx < e_end {
					stk[top_idx].edge_idx = e_idx + 1
					v := g.neighbors.at(e_idx) or {
						partner_buf.destroy()
						unsafe {
							color.free()
							pair.free()
							dist.free()
							q.free()
							stk.free()
						}
						return err
					}
					pu := pair[v]
					if pu == -1 {
						pair[v] = u
						pair[u] = v
						for i := top_idx; i >= 1; i-- {
							pv := stk[i].from_v
							prev_u := stk[i - 1].u
							pair[pv] = prev_u
							pair[prev_u] = pv
						}
						augmented = true
						match_size++
					} else if dist[pu] == dist[u] + 1 {
						stk << HkFrame{
							u:        pu
							edge_idx: g.offsets.at(pu) or {
								partner_buf.destroy()
								unsafe {
									color.free()
									pair.free()
									dist.free()
									q.free()
									stk.free()
								}
								return err
							}
							end_idx:  g.offsets.at(pu + 1) or {
								partner_buf.destroy()
								unsafe {
									color.free()
									pair.free()
									dist.free()
									q.free()
									stk.free()
								}
								return err
							}
							from_v:   v
						}
					}
				} else {
					dist[u] = -1
					stk.delete_last()
				}
			}
		}
	}

	unsafe {
		color.free()
		dist.free()
		q.free()
		stk.free()
	}
	for i := 0; i < n; i++ {
		partner_buf.set(i, pair[i]) or {
			partner_buf.destroy()
			unsafe { pair.free() }
			return err
		}
	}
	unsafe { pair.free() }
	return Matching{
		gid:         g.gid
		n_nodes:     n
		match_size:  match_size
		partner_buf: partner_buf
		initialized: true
	}
}
