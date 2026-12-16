module graph

import base.context as bctx
import base.resources
import math

fn lcg_next(state u64) u64 {
	return state * 6364136223846793005 + 1442695040888963407
}

fn floyd_warshall_oracle(n int, adj [][]f64) [][]f64 {
	mut d := [][]f64{cap: n}
	for i := 0; i < n; i++ {
		mut row := []f64{len: n, init: math.inf(1)}
		for j := 0; j < n; j++ {
			row[j] = adj[i][j]
		}
		row[i] = math.min(row[i], 0.0)
		d << row
	}
	for k := 0; k < n; k++ {
		for i := 0; i < n; i++ {
			if math.is_inf(d[i][k], 1) {
				continue
			}
			for j := 0; j < n; j++ {
				if math.is_inf(d[k][j], 1) {
					continue
				}
				cand := d[i][k] + d[k][j]
				if cand < d[i][j] {
					d[i][j] = cand
				}
			}
		}
	}
	return d
}

fn alloc_matrix(n int) [][]f64 {
	mut d := [][]f64{cap: n}
	for i := 0; i < n; i++ {
		d << []f64{len: n, init: math.inf(1)}
	}
	return d
}

fn free_matrix(mut mat [][]f64) {
	for i := 0; i < mat.len; i++ {
		unsafe { mat[i].free() }
	}
	unsafe { mat.free() }
}

fn verify_path_valid(g &CsrGraph, p &Path, s int, t int, adj [][]f64) ! {
	assert p.is_reachable()
	plen := p.len()
	assert plen >= 1
	mut nodes := []int{len: plen, init: 0}
	defer {
		unsafe { nodes.free() }
	}
	copied := p.copy_nodes_into(mut nodes)!
	assert copied == plen
	assert nodes[0] == s
	assert nodes[plen - 1] == t
	mut sum_w := 0.0
	for i := 0; i + 1 < plen; i++ {
		u := nodes[i]
		v := nodes[i + 1]
		nu := g.node(u)!
		nv := g.node(v)!
		has_e := g.has_edge(nu, nv)!
		assert has_e
		assert !math.is_inf(adj[u][v], 1)
		sum_w += adj[u][v]
	}
	tc := p.total_cost()!
	assert math.abs(tc - sum_w) <= 1e-12
}

fn test_graph_error_code_range() {
	assert err_invalid_policy >= 232000 && err_invalid_weight <= 232499
}

fn test_law_shortest_paths_match_floyd_warshall_oracle() ! {
	mut rng := u64(0x5eed1234abcd5678)
	mut bg := bctx.background()
	n := 7
	for trial := 0; trial < 20; trial++ {
		is_undir := (trial % 2) == 1
		cfg := GraphBuilderConfig{
			node_count:       n
			max_edges:        n * n
			directedness:     if is_undir { Directedness.undirected } else { Directedness.directed }
			duplicate_policy: .keep_min_weight
			self_loop_policy: .reject
			weight_policy:    .non_negative_only
			nan_policy:       .reject
		}
		mut b := new_graph_builder(cfg)!
		mut adj := alloc_matrix(n)
		defer {
			free_matrix(mut adj)
		}
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				if i == j {
					continue
				}
				if is_undir && i > j {
					continue
				}
				rng = lcg_next(rng)
				if (rng % 100) < 40 {
					w := f64(1 + int((rng >> 8) % 16))
					b.add_edge(i, j, w)!
					if w < adj[i][j] {
						adj[i][j] = w
						if is_undir {
							adj[j][i] = w
						}
					}
				}
			}
		}
		mut g := b.build()!
		mut oracle := floyd_warshall_oracle(n, adj)
		for s := 0; s < n; s++ {
			for t := 0; t < n; t++ {
				ns := g.node(s)!
				nt := g.node(t)!
				mut p_dij := g.shortest_path(&bg, ns, nt, strict_dijkstra_config())!
				mut p_bf := g.shortest_path(&bg, ns, nt, strict_bellman_ford_config())!
				if math.is_inf(oracle[s][t], 1) {
					assert !p_dij.is_reachable()
					assert !p_bf.is_reachable()
				} else {
					verify_path_valid(&g, &p_dij, s, t, adj)!
					verify_path_valid(&g, &p_bf, s, t, adj)!
					cd := p_dij.total_cost()!
					cb := p_bf.total_cost()!
					assert math.abs(cd - oracle[s][t]) <= 1e-12
					assert math.abs(cb - oracle[s][t]) <= 1e-12
				}
				p_dij.destroy()
				p_bf.destroy()
			}
		}
		free_matrix(mut oracle)
		g.destroy()
		b.destroy()
	}
	bg.destroy()
}

fn test_law_dag_dp_and_topological_order_invariant() ! {
	mut rng := u64(0x9876543210fedcba)
	mut bg := bctx.background()
	n := 8
	for trial := 0; trial < 15; trial++ {
		cfg := GraphBuilderConfig{
			node_count:       n
			max_edges:        n * n
			directedness:     .directed
			duplicate_policy: .keep_min_weight
			self_loop_policy: .reject
			weight_policy:    .allow_negative
			nan_policy:       .reject
		}
		mut b := new_graph_builder(cfg)!
		mut perm := []int{len: n, init: index}
		defer {
			unsafe { perm.free() }
		}
		for i := n - 1; i > 0; i-- {
			rng = lcg_next(rng)
			j := int(rng % u64(i + 1))
			tmp := perm[i]
			perm[i] = perm[j]
			perm[j] = tmp
		}
		mut adj_dag := alloc_matrix(n)
		defer {
			free_matrix(mut adj_dag)
		}
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				rng = lcg_next(rng)
				if (rng % 100) < 45 {
					u := perm[i]
					v := perm[j]
					w := f64(int((rng >> 8) % 21) - 10)
					b.add_edge(u, v, w)!
					if w < adj_dag[u][v] {
						adj_dag[u][v] = w
					}
				}
			}
		}
		mut g := b.build()!
		mut topo := g.topological_sort(&bg)!
		mut order := []int{len: n, init: 0}
		defer {
			unsafe { order.free() }
		}
		_ = topo.copy_order_into(mut order)!
		mut pos := []int{len: n, init: -1}
		defer {
			unsafe { pos.free() }
		}
		for idx, v in order {
			assert v >= 0 && v < n
			assert pos[v] == -1
			pos[v] = idx
		}
		for u := 0; u < n; u++ {
			for v := 0; v < n; v++ {
				if !math.is_inf(adj_dag[u][v], 1) {
					assert pos[u] < pos[v]
				}
			}
		}

		mut oracle := floyd_warshall_oracle(n, adj_dag)
		for s := 0; s < n; s++ {
			for t := 0; t < n; t++ {
				ns := g.node(s)!
				nt := g.node(t)!
				mut p_dag := g.shortest_path(&bg, ns, nt, strict_dag_dp_config())!
				mut p_bf := g.shortest_path(&bg, ns, nt, strict_bellman_ford_config())!
				if math.is_inf(oracle[s][t], 1) {
					assert !p_dag.is_reachable()
					assert !p_bf.is_reachable()
				} else {
					verify_path_valid(&g, &p_dag, s, t, adj_dag)!
					cd := p_dag.total_cost()!
					cb := p_bf.total_cost()!
					assert math.abs(cd - oracle[s][t]) <= 1e-12
					assert math.abs(cb - oracle[s][t]) <= 1e-12
				}
				p_dag.destroy()
				p_bf.destroy()
			}
		}
		free_matrix(mut oracle)
		topo.destroy()
		g.destroy()
		b.destroy()
	}
	bg.destroy()
}

fn verify_scc_mutual_reachability(g &CsrGraph, scc &Components, oracle [][]f64, n int) ! {
	for i := 0; i < n; i++ {
		ni := g.node(i)!
		ci := scc.component_of(ni)!
		assert ci >= 0 && ci < scc.component_count()
		for j := 0; j < n; j++ {
			nj := g.node(j)!
			mutual := !math.is_inf(oracle[i][j], 1) && !math.is_inf(oracle[j][i], 1)
			same := scc.same_component(ni, nj)!
			assert same == mutual
		}
	}
}

fn run_scc_trial(bg &bctx.Context, rng_in u64, n int) !u64 {
	mut rng := rng_in
	cfg := strict_directed_builder_config(n, n * n)!
	mut b := new_graph_builder(cfg)!
	mut adj_scc := alloc_matrix(n)
	defer {
		free_matrix(mut adj_scc)
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			rng = lcg_next(rng)
			if (rng % 100) < 30 {
				b.add_edge(i, j, 1.0)!
				adj_scc[i][j] = 1.0
			}
		}
	}
	mut g := b.build()!
	b.destroy()
	mut oracle := floyd_warshall_oracle(n, adj_scc)
	mut scc := g.components(bg, .strongly_connected)!
	verify_scc_mutual_reachability(&g, &scc, oracle, n)!
	scc.destroy()
	free_matrix(mut oracle)
	g.destroy()
	return rng
}

fn test_law_scc_mutual_reachability_and_bipartite_optimality() ! {
	mut rng := u64(0xdeadbeefcafebabe)
	mut bg := bctx.background()
	n := 7
	for trial := 0; trial < 15; trial++ {
		rng = run_scc_trial(&bg, rng, n)!
	}
	bg.destroy()
}

fn verify_bipartite_trial(ug &CsrGraph, m &Matching, mask_adj []int) ! {
	// Independent exact bitmask DP for max matching on 4x4
	mut dp := []int{len: 16, init: 0}
	defer {
		unsafe { dp.free() }
	}
	for u := 0; u < 4; u++ {
		mut next_dp := []int{len: 16, init: 0}
		for mask := 0; mask < 16; mask++ {
			if dp[mask] > next_dp[mask] {
				next_dp[mask] = dp[mask]
			}
			for v := 0; v < 4; v++ {
				if (mask_adj[u] & (1 << v)) != 0 && (mask & (1 << v)) == 0 {
					nm := mask | (1 << v)
					if dp[mask] + 1 > next_dp[nm] {
						next_dp[nm] = dp[mask] + 1
					}
				}
			}
		}
		for mask := 0; mask < 16; mask++ {
			dp[mask] = next_dp[mask]
		}
		unsafe { next_dp.free() }
	}
	mut best := 0
	for mask := 0; mask < 16; mask++ {
		if dp[mask] > best {
			best = dp[mask]
		}
	}
	assert m.size() == best

	// Verify matching validity: symmetric partners & existing edges
	mut seen_edges := 0
	for u := 0; u < 8; u++ {
		nu := ug.node(u)!
		partner, matched := m.partner_of(nu)!
		if matched {
			has_e := ug.has_edge(nu, partner)!
			assert has_e
			back, back_ok := m.partner_of(partner)!
			assert back_ok && back.equals(nu)
			seen_edges++
		}
	}
	assert seen_edges == 2 * m.size()
}

fn run_bipartite_trial(bg &bctx.Context, rng_in u64) !u64 {
	mut rng := rng_in
	ucfg := strict_undirected_builder_config(8, 16)!
	mut ub := new_graph_builder(ucfg)!
	mut mask_adj := []int{len: 4, init: 0}
	defer {
		unsafe { mask_adj.free() }
	}
	for u := 0; u < 4; u++ {
		for v := 0; v < 4; v++ {
			rng = lcg_next(rng)
			if (rng % 100) < 50 {
				ub.add_edge(u, 4 + v, 1.0)!
				mask_adj[u] |= (1 << v)
			}
		}
	}
	mut ug := ub.build()!
	ub.destroy()
	mut m := ug.bipartite_matching(bg)!
	verify_bipartite_trial(&ug, &m, mask_adj)!
	m.destroy()
	ug.destroy()
	return rng
}

fn test_law_bipartite_optimality() ! {
	mut rng := u64(0x123456789abcdef0)
	mut bg := bctx.background()
	// Bipartite matching optimality vs independent bitmask DP on 4+4 bipartite graphs
	for trial := 0; trial < 15; trial++ {
		rng = run_bipartite_trial(&bg, rng)!
	}
	bg.destroy()
}

fn run_small_weight_oracle_trial(bg &bctx.Context, rng_in u64, n int, max_w int, is_undir bool) !u64 {
	mut rng := rng_in
	cfg := GraphBuilderConfig{
		node_count:       n
		max_edges:        n * n * 2
		directedness:     if is_undir { Directedness.undirected } else { Directedness.directed }
		duplicate_policy: .allow_parallel
		self_loop_policy: .allow
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	mut b := new_graph_builder(cfg)!
	mut adj := alloc_matrix(n)
	defer {
		free_matrix(mut adj)
	}
	// Plant an explicit 0-weight cycle among nodes 0..2 when n >= 4 to stress 0-cycles
	if n >= 4 {
		b.add_edge(0, 1, 0.0)!
		b.add_edge(1, 2, 0.0)!
		b.add_edge(2, 0, 0.0)!
		adj[0][1] = 0.0
		adj[1][2] = 0.0
		adj[2][0] = 0.0
		if is_undir {
			adj[1][0] = 0.0
			adj[2][1] = 0.0
			adj[0][2] = 0.0
		}
	}
	// Keep last node isolated on half the trials to exercise unreachable targets
	active_n := if (rng & 1) == 0 && n >= 4 { n - 1 } else { n }
	for i := 0; i < active_n; i++ {
		for j := 0; j < active_n; j++ {
			if is_undir && i > j {
				continue
			}
			rng = lcg_next(rng)
			if (rng % 100) < 35 {
				w := f64(int((rng >> 8) % u64(max_w + 1)))
				b.add_edge(i, j, w)!
				if w < adj[i][j] {
					adj[i][j] = w
					if is_undir {
						adj[j][i] = w
					}
				}
				// Add a parallel edge 25% of the time with another valid weight
				rng = lcg_next(rng)
				if (rng % 4) == 0 {
					w2 := f64(int((rng >> 8) % u64(max_w + 1)))
					b.add_edge(i, j, w2)!
					if w2 < adj[i][j] {
						adj[i][j] = w2
						if is_undir {
							adj[j][i] = w2
						}
					}
				}
			}
		}
	}
	mut g := b.build()!
	b.destroy()
	mut oracle := floyd_warshall_oracle(n, adj)
	defer {
		free_matrix(mut oracle)
	}
	dial_cfg := strict_dial_config(max_w)!
	for s := 0; s < n; s++ {
		for t := 0; t < n; t++ {
			ns := g.node(s)!
			nt := g.node(t)!
			expected := oracle[s][t]
			mut p_dij := g.shortest_path(bg, ns, nt, strict_dijkstra_config())!
			mut p_dial := g.shortest_path(bg, ns, nt, dial_cfg)!
			if math.is_inf(expected, 1) {
				assert !p_dij.is_reachable()
				assert !p_dial.is_reachable()
			} else {
				verify_path_valid(&g, &p_dij, s, t, adj)!
				verify_path_valid(&g, &p_dial, s, t, adj)!
				assert p_dij.total_cost()! == expected
				assert p_dial.total_cost()! == expected
			}
			if max_w <= 1 {
				mut p_01 := g.shortest_path(bg, ns, nt, strict_zero_one_bfs_config())!
				if math.is_inf(expected, 1) {
					assert !p_01.is_reachable()
				} else {
					verify_path_valid(&g, &p_01, s, t, adj)!
					assert p_01.total_cost()! == expected
				}
				p_01.destroy()
			}
			p_dij.destroy()
			p_dial.destroy()
		}
	}
	g.destroy()
	return rng
}

fn test_law_zero_one_bfs_and_dial_match_dijkstra_oracle() ! {
	mut rng := u64(0xfeedface01234567)
	mut bg := bctx.background()
	weights := [0, 1, 16, 64]
	defer {
		unsafe { weights.free() }
	}
	for max_w in weights {
		for trial := 0; trial < 8; trial++ {
			is_undir := (trial % 2) == 1
			rng = run_small_weight_oracle_trial(&bg, rng, 9, max_w, is_undir)!
		}
	}
	bg.destroy()
}

fn verify_do_path_edges(g &CsrGraph, p &Path, s int, t int, d_td []int) ! {
	plen := p.len()
	assert plen == d_td[t] + 1
	assert (p.node_at(0)!).index() == s
	assert (p.node_at(plen - 1)!).index() == t
	for k := 0; k + 1 < plen; k++ {
		u_node := p.node_at(k)!
		v_node := p.node_at(k + 1)!
		has_e := g.has_edge(u_node, v_node)!
		assert has_e
		assert d_td[u_node.index()] == k
		assert d_td[v_node.index()] == k + 1
	}
}

fn verify_do_single_pair(bg &bctx.Context, g &CsrGraph, rev &ReverseIndex, s int, t int, d_td []int, sp_cfg ShortestPathConfig) ! {
	ns := g.node(s)!
	nt := g.node(t)!
	mut p_td := g.shortest_path(bg, ns, nt, strict_bfs_config())!
	mut p_do := g.shortest_path(bg, ns, nt, sp_cfg)!
	mut p_dr := g.shortest_path_with_reverse(bg, ns, nt, rev, sp_cfg)!
	td_reach := p_td.is_reachable()
	do_reach := p_do.is_reachable()
	dr_reach := p_dr.is_reachable()
	assert do_reach == td_reach
	assert dr_reach == td_reach
	if td_reach {
		exp_cost := p_td.total_cost()!
		do_cost := p_do.total_cost()!
		dr_cost := p_dr.total_cost()!
		assert do_cost == exp_cost
		assert dr_cost == exp_cost
		assert int(exp_cost) == d_td[t]
		verify_do_path_edges(g, &p_do, s, t, d_td)!
		verify_do_path_edges(g, &p_dr, s, t, d_td)!
	}
	p_td.destroy()
	p_do.destroy()
	p_dr.destroy()
}

fn verify_do_bfs_parity_on_graph(bg &bctx.Context, g &CsrGraph, sources []int) ! {
	n := g.node_count()
	mut fr := new_frontier(n, n)!
	mut d_td := []int{len: n, init: -1}
	mut d_do := []int{len: n, init: -1}
	mut d_rev := []int{len: n, init: -1}
	mut rev := g.build_reverse_index(bg)!
	defer {
		fr.destroy()
		rev.destroy()
		unsafe {
			d_td.free()
			d_do.free()
			d_rev.free()
		}
	}
	alphas := [2, 6, 14]
	betas := [4, 12, 24]
	mut targets := [0, 0, 0]
	defer {
		unsafe {
			alphas.free()
			betas.free()
			targets.free()
		}
	}
	for s in sources {
		ns := g.node(s)!
		reached_td := g.bfs_distances_into(bg, ns, mut fr, mut d_td)!
		targets[0] = s
		targets[1] = (s + n / 3) % n
		targets[2] = n - 1
		for idx, alpha in alphas {
			beta := betas[idx]
			dcfg := BfsDirectionConfig{
				alpha:           alpha
				beta:            beta
				max_relaxations: resources.unlimited_limit()
			}
			rep1 := g.bfs_distances_direction_optimizing_into(bg, ns, mut d_do, dcfg)!
			rep2 := g.bfs_distances_direction_optimizing_with_reverse_into(bg, ns, &rev, mut
				d_rev, dcfg)!
			assert rep1.reached_count == reached_td
			assert rep2.reached_count == reached_td
			for i := 0; i < n; i++ {
				assert d_do[i] == d_td[i]
				assert d_rev[i] == d_td[i]
			}
			// Sample single-pair shortest paths (reachable & unreachable targets)
			sp_cfg := strict_bfs_direction_optimizing_config_with(alpha, beta, resources.unlimited_limit())!
			for t in targets {
				verify_do_single_pair(bg, g, &rev, s, t, d_td, sp_cfg)!
			}
		}
	}
}

fn test_law_direction_optimizing_bfs_matches_top_down_oracle() ! {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	mut rng := u64(0x76543210fedcba98)
	sources_small := [0, 37, 250]
	dir_modes := [false, true]
	defer {
		unsafe {
			sources_small.free()
			dir_modes.free()
		}
	}

	// 1. Power-law / RMAT-like (undirected & directed, 1024 nodes)
	for is_dir in dir_modes {
		n_pow2 := 10
		n := 1 << n_pow2
		m := n * 12
		mut b := new_graph_builder(GraphBuilderConfig{
			node_count:       n
			max_edges:        m
			directedness:     if is_dir { Directedness.directed } else { Directedness.undirected }
			duplicate_policy: .keep_min_weight
			self_loop_policy: .reject
			weight_policy:    .non_negative_only
			nan_policy:       .reject
		})!
		for _ in 0 .. m {
			mut u := 0
			mut v := 0
			for bit := 0; bit < n_pow2; bit++ {
				rng = lcg_next(rng)
				p := int(rng % 100)
				step := 1 << (n_pow2 - 1 - bit)
				if p < 57 {
				} else if p < 76 {
					v += step
				} else if p < 95 {
					u += step
				} else {
					u += step
					v += step
				}
			}
			if u != v {
				b.add_edge(u, v, 1.0)!
			}
		}
		mut g := b.build()!
		b.destroy()
		verify_do_bfs_parity_on_graph(&bg, &g, sources_small)!
		g.destroy()
	}

	// 2. Erdős–Rényi random (undirected & directed, 1000 nodes)
	for is_dir in dir_modes {
		n := 1000
		m := 8000
		mut b := new_graph_builder(GraphBuilderConfig{
			node_count:       n
			max_edges:        m
			directedness:     if is_dir { Directedness.directed } else { Directedness.undirected }
			duplicate_policy: .keep_min_weight
			self_loop_policy: .reject
			weight_policy:    .non_negative_only
			nan_policy:       .reject
		})!
		for _ in 0 .. m {
			rng = lcg_next(rng)
			u := int(rng % u64(n))
			rng = lcg_next(rng)
			v := int(rng % u64(n))
			if u != v {
				b.add_edge(u, v, 1.0)!
			}
		}
		mut g := b.build()!
		b.destroy()
		verify_do_bfs_parity_on_graph(&bg, &g, sources_small)!
		g.destroy()
	}

	// 3. Small-world (Watts-Strogatz-like, 1000 nodes)
	{
		n := 1000
		k_half := 6
		mut b := new_graph_builder(GraphBuilderConfig{
			node_count:       n
			max_edges:        n * k_half
			directedness:     .undirected
			duplicate_policy: .keep_min_weight
			self_loop_policy: .reject
			weight_policy:    .non_negative_only
			nan_policy:       .reject
		})!
		for u := 0; u < n; u++ {
			for d := 1; d <= k_half; d++ {
				mut v := (u + d) % n
				rng = lcg_next(rng)
				if (rng % 100) < 10 {
					rng = lcg_next(rng)
					v = int(rng % u64(n))
				}
				if u != v {
					b.add_edge(u, v, 1.0)!
				}
			}
		}
		mut g := b.build()!
		b.destroy()
		verify_do_bfs_parity_on_graph(&bg, &g, sources_small)!
		g.destroy()
	}

	// 4. High-diameter 2D Grid (32x32 = 1024 nodes)
	{
		side := 32
		n := side * side
		mut b := new_graph_builder(strict_undirected_builder_config(n, n * 2)!)!
		for r := 0; r < side; r++ {
			for c := 0; c < side; c++ {
				u := r * side + c
				if c + 1 < side {
					b.add_edge(u, u + 1, 1.0)!
				}
				if r + 1 < side {
					b.add_edge(u, u + side, 1.0)!
				}
			}
		}
		mut g := b.build()!
		b.destroy()
		verify_do_bfs_parity_on_graph(&bg, &g, sources_small)!
		g.destroy()
	}

	// 5. Disconnected multi-component graph with parallel edges & self-loops
	{
		n := 300
		mut b := new_graph_builder(GraphBuilderConfig{
			node_count:       n
			max_edges:        2000
			directedness:     .undirected
			duplicate_policy: .allow_parallel
			self_loop_policy: .allow
			weight_policy:    .non_negative_only
			nan_policy:       .reject
		})!
		// Component A: dense cluster [0..120) with explicit self-loops & parallel edges,
		// Component B: sparse [120..220), Isolated: [220..300)
		b.add_edge(0, 0, 1.0)!
		b.add_edge(5, 5, 1.0)!
		b.add_edge(0, 1, 1.0)!
		b.add_edge(0, 1, 1.0)!
		b.add_edge(120, 120, 1.0)!
		for _ in 0 .. 1200 {
			rng = lcg_next(rng)
			u := int(rng % 120)
			rng = lcg_next(rng)
			v := int(rng % 120)
			b.add_edge(u, v, 1.0)!
		}
		for i := 120; i < 219; i++ {
			b.add_edge(i, i + 1, 1.0)!
		}
		mut g := b.build()!
		b.destroy()
		srcs := [0, 120, 250]
		defer {
			unsafe { srcs.free() }
		}
		verify_do_bfs_parity_on_graph(&bg, &g, srcs)!
		g.destroy()
	}
}
