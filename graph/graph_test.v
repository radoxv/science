module graph

import base.context as bctx
import base.errors
import base.resources
import math

fn test_graph_config_validation_and_zero_values() {
	bcfg := GraphBuilderConfig{}
	if _ := bcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	pcfg := ShortestPathConfig{}
	if _ := pcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_g := CsrGraph{}
	assert !zero_g.is_valid()
	assert zero_g.id() == 0
	assert zero_g.version() == 0
	assert zero_g.directedness() == .unset
	assert zero_g.node_count() == 0
	assert zero_g.edge_count() == 0
	assert !zero_g.has_negative_weights()
	zero_g.destroy()
	mut zero_f := Frontier{}
	assert !zero_f.is_valid()
	assert zero_f.len() == 0
	assert zero_f.cap() == 0
	assert zero_f.max_nodes() == 0
	assert zero_f.is_empty()
	zero_f.destroy()
	mut zero_p := Path{}
	assert !zero_p.is_valid()
	zero_p.destroy()
	mut zero_t := TopoOrder{}
	assert !zero_t.is_valid()
	zero_t.destroy()
	mut zero_c := Components{}
	assert !zero_c.is_valid()
	zero_c.destroy()
	mut zero_m := Matching{}
	assert !zero_m.is_valid()
	zero_m.destroy()
	zero_nid := NodeId{}
	assert !zero_nid.is_valid()
	assert zero_nid.index() == -1
	assert zero_nid.graph_id() == 0
}

fn verify_edgeless_graph(g0 &CsrGraph) ! {
	assert g0.is_valid()
	assert g0.node_count() == 3
	assert g0.edge_count() == 0
	n0 := g0.node(0)!
	n1 := g0.node(1)!
	has_01 := g0.has_edge(n0, n1)!
	assert !has_01
	deg0 := g0.out_degree(n0)!
	assert deg0 == 0
}

fn verify_builder_policy_rejections(mut b GraphBuilder) ! {
	if _ := b.add_edge(-1, 0, 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_edge
		errors.destroy_error(err)
	}
	if _ := b.add_edge(0, 0, 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_self_loop_denied
		errors.destroy_error(err)
	}
	if _ := b.add_edge(0, 1, math.nan()) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := b.add_edge(0, 1, math.inf(1)) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := b.add_edge(0, 1, -0.5) {
		assert false
	} else {
		assert errors.code_of(err) == err_negative_weight
		errors.destroy_error(err)
	}

	b.add_edge(0, 1, 2.0)!
	b.add_edge(0, 1, 3.0)!
	if _ := b.build() {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_edge
		errors.destroy_error(err)
	}

	b.clear()
	assert b.edge_count() == 0
	b.add_edge(0, 1, 1.0)!
	b.add_edge(1, 2, 1.0)!
	b.add_edge(2, 0, 1.0)!
	b.add_edge(0, 2, 1.0)!
	if _ := b.add_edge(1, 0, 1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert b.edge_count() == 4
}

fn test_builder_policies_and_edgeless_graph() ! {
	cfg := strict_directed_builder_config(3, 4)!
	mut b := new_graph_builder(cfg)!
	mut g0 := b.build()!
	verify_edgeless_graph(&g0)!
	g0.destroy()
	verify_builder_policy_rejections(mut b)!
	b.destroy()
}

fn verify_budget_duplicate_path(g &CsrGraph, n0 NodeId, n2 NodeId) ! {
	mut bg := bctx.background()
	mut p := g.shortest_path(&bg, n0, n2, strict_bellman_ford_config())!
	tc := p.total_cost()!
	assert tc == 1.5
	p.destroy()
	bg.destroy()
}

fn verify_budget_duplicate_graph(g &CsrGraph) ! {
	assert g.edge_count() == 2
	assert g.has_negative_weights()
	n0 := g.node(0)!
	n2 := g.node(2)!
	has_02 := g.has_edge(n0, n2)!
	has_20 := g.has_edge(n2, n0)!
	assert has_02
	assert has_20
	verify_budget_duplicate_path(g, n0, n2)!
}

fn test_builder_budget_and_duplicate_policies() ! {
	cfg_min := GraphBuilderConfig{
		node_count:       3
		max_edges:        6
		directedness:     .undirected
		duplicate_policy: .keep_min_weight
		self_loop_policy: .allow
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut b := new_graph_builder(cfg_min)!
	b.add_edge(2, 0, 5.0)!
	b.add_edge(0, 2, 1.5)!
	b.add_edge(1, 1, -2.0)!
	mut g := b.build()!
	b.destroy()
	verify_budget_duplicate_graph(&g)!
	g.destroy()
}

fn test_builder_budget_exhaustion() ! {
	cfg_min := GraphBuilderConfig{
		node_count:       3
		max_edges:        6
		directedness:     .undirected
		duplicate_policy: .keep_min_weight
		self_loop_policy: .allow
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut tight_budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(16)
			hard: resources.finite_limit(16)
		}
		max_active_leases: 4
	})!
	if mut _ := new_graph_builder_with_budget(cfg_min, mut tight_budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	tight_budget.destroy()
}

fn test_fresh_gid_on_rebuild_and_cross_graph_node_rejected() ! {
	cfg := strict_directed_builder_config(3, 4)!
	mut b := new_graph_builder(cfg)!
	b.add_edge(0, 1, 1.0)!
	mut g1 := b.build()!
	mut g2 := b.build()!
	assert g1.id() != 0 && g2.id() != 0 && g1.id() != g2.id()

	n1_0 := g1.node(0)!
	n2_1 := g2.node(1)!
	if _ := g2.out_degree(n1_0) {
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}
	if _ := g2.has_edge(n1_0, n2_1) {
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}

	// copy_neighbors_into error atomicity
	mut dst_small := []int{len: 0}
	defer {
		unsafe { dst_small.free() }
	}
	if _ := g1.copy_neighbors_into(mut dst_small, n1_0) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut dst_ok := [-1]
	defer {
		unsafe { dst_ok.free() }
	}
	deg := g1.copy_neighbors_into(mut dst_ok, n1_0)!
	assert deg == 1 && dst_ok[0] == 1
	g2.destroy()
	g1.destroy()
	b.destroy()
}

fn test_frontier_outcomes_and_bfs_overflow_atomicity() ! {
	mut f := new_frontier(4, 2)!
	assert f.try_push(0)! == .enqueued
	assert f.try_push(1)! == .enqueued
	// Already present even when ring is full!
	assert f.try_push(0)! == .already_present
	// Distinct vertex when full -> .full
	assert f.try_push(2)! == .full
	if _ := f.push(2) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := f.try_push(4) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_node
		errors.destroy_error(err)
	}
	assert (f.pop() or { -1 }) == 0
	assert !f.contains(0)
	assert f.contains(1)

	// BFS overflow atomicity
	cfg := strict_directed_builder_config(4, 4)!
	mut b := new_graph_builder(cfg)!
	b.add_edge(0, 1, 1.0)!
	b.add_edge(0, 2, 1.0)!
	b.add_edge(0, 3, 1.0)!
	mut g := b.build()!
	mut bg := bctx.background()
	s := g.node(0)!
	mut dst := [-9, -9, -9, -9]
	defer {
		unsafe { dst.free() }
	}
	if _ := g.bfs_distances_into(&bg, s, mut f, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9
	assert f.is_empty()

	mut f_ok := new_frontier(4, 4)!
	reached := g.bfs_distances_into(&bg, s, mut f_ok, mut dst)!
	assert reached == 4
	assert dst[0] == 0 && dst[1] == 1 && dst[2] == 1 && dst[3] == 1
	f_ok.destroy()
	f.destroy()
	bg.destroy()
	g.destroy()
	b.destroy()
}

fn test_shortest_paths_dijkstra_bellman_ford_dag_dp_and_bfs() ! {
	cfg := GraphBuilderConfig{
		node_count:       5
		max_edges:        10
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut b := new_graph_builder(cfg)!
	// Component 0->1->2 (valid), component 3<->4 (negative cycle unreachable from 0)
	b.add_edge(0, 1, 2.0)!
	b.add_edge(1, 2, -1.0)!
	b.add_edge(3, 4, -2.0)!
	b.add_edge(4, 3, -2.0)!
	mut g := b.build()!
	mut bg := bctx.background()
	n0 := g.node(0)!
	n2 := g.node(2)!
	n3 := g.node(3)!

	// Dijkstra rejects negative weights
	if mut _ := g.shortest_path(&bg, n0, n2, strict_dijkstra_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_negative_weight
		errors.destroy_error(err)
	}

	// Bellman-Ford ignores disconnected negative cycle
	mut p_bf := g.shortest_path(&bg, n0, n2, strict_bellman_ford_config())!
	assert p_bf.is_reachable()
	assert p_bf.total_cost()! == 1.0
	assert p_bf.len() == 3
	p_bf.destroy()

	// Bellman-Ford fails on source-reachable negative cycle
	if mut _ := g.shortest_path(&bg, n3, n2, strict_bellman_ford_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Unreachable target
	mut p_unreach := g.shortest_path(&bg, n0, n3, strict_bfs_config())!
	assert !p_unreach.is_reachable()
	if _ := p_unreach.total_cost() {
		assert false
	} else {
		assert errors.code_of(err) == err_unreachable
		errors.destroy_error(err)
	}
	p_unreach.destroy()

	// DAG DP rejects cycle
	if mut _ := g.shortest_path(&bg, n0, n2, strict_dag_dp_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_cycle_detected
		errors.destroy_error(err)
	}
	bg.destroy()
	g.destroy()
	b.destroy()
}

fn verify_scc_pair(g &CsrGraph, scc &Components) ! {
	assert scc.component_count() == 3
	n0 := g.node(0)!
	n1 := g.node(1)!
	n2 := g.node(2)!
	same_01 := scc.same_component(n0, n1)!
	same_02 := scc.same_component(n0, n2)!
	assert same_01
	assert !same_02
}

fn verify_structure_components_and_matching(g &CsrGraph, bg &bctx.Context) ! {
	topo := g.analyze_topology(bg)!
	assert topo.is_valid()
	assert topo.graph_id() == g.id()
	assert topo.version() == g.version()
	assert !topo.is_dag()
	assert topo.component_count() == 2

	mut scc := g.components(bg, .strongly_connected)!
	verify_scc_pair(g, &scc)!
	scc.destroy()

	// Directed graph rejects bipartite_matching
	if mut _ := g.bipartite_matching(bg) {
		assert false
	} else {
		assert errors.code_of(err) == err_undirected_required
		errors.destroy_error(err)
	}
}

fn test_structure_topo_components_topology_and_matching() ! {
	cfg := strict_directed_builder_config(4, 6)!
	mut b := new_graph_builder(cfg)!
	b.add_edge(0, 1, 1.0)!
	b.add_edge(1, 0, 1.0)!
	b.add_edge(1, 2, 1.0)!
	// 3 is isolated
	mut g := b.build()!
	b.destroy()
	mut bg := bctx.background()
	verify_structure_components_and_matching(&g, &bg)!
	bg.destroy()
	g.destroy()
}

fn verify_k33_matching(ug &CsrGraph, m &Matching) ! {
	assert m.size() == 3
	u0 := ug.node(0)!
	u0_matched := m.is_matched(u0)!
	assert u0_matched
}

fn test_bipartite_matching() ! {
	mut bg := bctx.background()
	ucfg := strict_undirected_builder_config(6, 12)!
	mut ub := new_graph_builder(ucfg)!
	for u in 0 .. 3 {
		for v in 3 .. 6 {
			ub.add_edge(u, v, 1.0)!
		}
	}
	mut ug := ub.build()!
	ub.destroy()
	mut m := ug.bipartite_matching(&bg)!
	verify_k33_matching(&ug, &m)!
	m.destroy()
	ug.destroy()
	bg.destroy()
}

fn test_bipartite_matching_odd_cycle_rejected() ! {
	mut bg := bctx.background()
	// Odd cycle rejected
	ucfg_odd := strict_undirected_builder_config(3, 3)!
	mut ob := new_graph_builder(ucfg_odd)!
	ob.add_edge(0, 1, 1.0)!
	ob.add_edge(1, 2, 1.0)!
	ob.add_edge(2, 0, 1.0)!
	mut og := ob.build()!
	if mut _ := og.bipartite_matching(&bg) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_bipartite
		errors.destroy_error(err)
	}
	og.destroy()
	ob.destroy()
	bg.destroy()
}

fn test_cooperative_cancellation_and_deadline() ! {
	cfg := strict_directed_builder_config(3, 2)!
	mut b := new_graph_builder(cfg)!
	b.add_edge(0, 1, 1.0)!
	mut g := b.build()!
	n0 := g.node(0)!
	n1 := g.node(1)!

	mut bg := bctx.background()
	mut cctx, mut cancel_h := bctx.with_cancel_bounded(mut bg, 2, 2)!
	cancel_h.cancel()
	if mut _ := g.shortest_path(&cctx, n0, n1, strict_dijkstra_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	cancel_h.close()
	cctx.destroy()

	mut dctx, mut dcancel_h := bctx.with_deadline_bounded(mut bg, 1, 2, 2)!
	if mut _ := g.shortest_path(&dctx, n0, n1, strict_dijkstra_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	dcancel_h.close()
	dctx.destroy()
	bg.destroy()
	g.destroy()
	b.destroy()
}

fn test_shortest_path_cost_overflow_and_builder_with_budget() ! {
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(1 << 20)
			hard: resources.finite_limit(1 << 20)
		}
		max_active_leases: 4
	})!
	cfg := strict_directed_builder_config(3, 4)!
	mut b := new_graph_builder_with_budget(cfg, mut budget)!
	b.add_edge(0, 1, math.max_f64)!
	b.add_edge(1, 2, math.max_f64)!
	mut g := b.build()!
	n0 := g.node(0)!
	n2 := g.node(2)!
	mut bg := bctx.background()

	if mut _ := g.shortest_path(&bg, n0, n2, strict_dijkstra_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if mut _ := g.shortest_path(&bg, n0, n2, strict_bellman_ford_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if mut _ := g.shortest_path(&bg, n0, n2, strict_dag_dp_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	bg.destroy()
	g.destroy()
	b.destroy()
	budget.destroy()
}
