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

fn test_zero_one_bfs_and_dial_config_validation() ! {
	// Dial requires explicit max_weight
	missing_mw := ShortestPathConfig{
		algorithm:       .dial_buckets
		max_relaxations: resources.unlimited_limit()
	}
	if _ := missing_mw.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	// Negative max_weight rejected
	if _ := strict_dial_config(-1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	// Exceeding hard cap rejected with err_limit_exceeded
	if _ := strict_dial_config(max_dial_bucket_weight + 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	// Boundary values 0 and max_dial_bucket_weight accepted
	cfg0 := strict_dial_config(0)!
	assert cfg0.algorithm == .dial_buckets
	cfg_max := strict_dial_config(max_dial_bucket_weight)!
	assert cfg_max.algorithm == .dial_buckets

	// Non-Dial algorithms reject explicit max_weight
	bad_01 := ShortestPathConfig{
		algorithm:       .zero_one_bfs
		max_relaxations: resources.unlimited_limit()
		max_weight:      1
	}
	if _ := bad_01.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	bad_dijk := ShortestPathConfig{
		algorithm:       .dijkstra
		max_relaxations: resources.unlimited_limit()
		max_weight:      4
	}
	if _ := bad_dijk.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}

fn test_zero_one_bfs_repeated_relaxation_zero_cycles_and_errors() ! {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	// Adversarial 0-1 graph forcing > V total deque pushes:
	// 0 pushes 2,3,4,5 to back (w=1) and 1 to front (w=0); then 1->2->3->4->5 (w=0)
	// relaxes all four to front while their stale copies stay in the back, plus 0-cycle 4->1.
	cfg_par := GraphBuilderConfig{
		node_count:       7
		max_edges:        20
		directedness:     .directed
		duplicate_policy: .allow_parallel
		self_loop_policy: .allow
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	mut b := new_graph_builder(cfg_par)!
	defer {
		b.destroy()
	}
	b.add_edge(0, 2, 1.0)!
	b.add_edge(0, 3, 1.0)!
	b.add_edge(0, 4, 1.0)!
	b.add_edge(0, 5, 1.0)!
	b.add_edge(0, 1, -0.0)! // -0.0 treated as integer 0
	b.add_edge(1, 2, 0.0)!
	b.add_edge(2, 3, 0.0)!
	b.add_edge(3, 4, 0.0)!
	b.add_edge(4, 5, 0.0)!
	b.add_edge(4, 1, 0.0)! // 0-weight cycle
	b.add_edge(2, 2, 0.0)! // 0-weight self-loop
	b.add_edge(2, 3, 1.0)! // parallel worse edge
	// Node 6 is unreachable
	mut g := b.build()!
	defer {
		g.destroy()
	}
	n0 := g.node(0)!
	n5 := g.node(5)!
	n6 := g.node(6)!

	mut p01 := g.shortest_path(&bg, n0, n5, strict_zero_one_bfs_config())!
	assert p01.is_reachable()
	assert p01.algorithm() == .zero_one_bfs
	assert p01.total_cost()! == 0.0
	assert p01.len() == 6
	p01.destroy()
	p01.destroy() // idempotent destroy

	// Self query s == t
	mut ps := g.shortest_path(&bg, n0, n0, strict_zero_one_bfs_config())!
	assert ps.is_reachable() && ps.total_cost()! == 0.0 && ps.len() == 1
	ps.destroy()

	// Unreachable target
	mut pu := g.shortest_path(&bg, n0, n6, strict_zero_one_bfs_config())!
	assert !pu.is_reachable()
	if _ := pu.total_cost() {
		assert false
	} else {
		assert errors.code_of(err) == err_unreachable
		errors.destroy_error(err)
	}
	pu.destroy()

	// Edgeless graph
	mut eb := new_graph_builder(strict_directed_builder_config(2, 2)!)!
	defer {
		eb.destroy()
	}
	mut eg := eb.build()!
	defer {
		eg.destroy()
	}
	mut ep0 := eg.shortest_path(&bg, eg.node(0)!, eg.node(0)!, strict_zero_one_bfs_config())!
	assert ep0.is_reachable() && ep0.total_cost()! == 0.0
	ep0.destroy()
	mut ep1 := eg.shortest_path(&bg, eg.node(0)!, eg.node(1)!, strict_zero_one_bfs_config())!
	assert !ep1.is_reachable()
	ep1.destroy()

	// Cross-graph NodeId rejected
	if mut _ := g.shortest_path(&bg, eg.node(0)!, n5, strict_zero_one_bfs_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}
	// Invalid NodeId{} rejected
	if mut _ := g.shortest_path(&bg, NodeId{}, n5, strict_zero_one_bfs_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_node
		errors.destroy_error(err)
	}
	// max_relaxations limit
	lim_cfg := ShortestPathConfig{
		algorithm:       .zero_one_bfs
		max_relaxations: resources.finite_limit(2)
	}
	if mut _ := g.shortest_path(&bg, n0, n5, lim_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	// Context cancellation & deadline
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2)!
	ch.cancel()
	if mut _ := g.shortest_path(&cctx, n0, n5, strict_zero_one_bfs_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	ch.close()
	cctx.destroy()
	mut dctx, mut dh := bctx.with_deadline_bounded(mut bg, 1, 2, 2)!
	if mut _ := g.shortest_path(&dctx, n0, n5, strict_zero_one_bfs_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	dh.close()
	dctx.destroy()
}

fn check_weight_reject(w f64, cfg ShortestPathConfig, expected_code int) ! {
	bcfg := GraphBuilderConfig{
		node_count:       2
		max_edges:        2
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .propagate
	}
	mut b := new_graph_builder(bcfg)!
	defer {
		b.destroy()
	}
	b.add_edge(0, 1, w)!
	mut g := b.build()!
	defer {
		g.destroy()
	}
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	if mut _ := g.shortest_path(&bg, g.node(0)!, g.node(1)!, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == expected_code
		errors.destroy_error(err)
	}
}

fn test_zero_one_bfs_and_dial_weight_rejections_and_overflow() ! {
	cfg01 := strict_zero_one_bfs_config()
	cfg_d8 := strict_dial_config(8)!
	cfg_d0 := strict_dial_config(0)!

	// Negative weights -> err_negative_weight
	check_weight_reject(-1.0, cfg01, err_negative_weight)!
	check_weight_reject(-0.5, cfg01, err_negative_weight)!
	check_weight_reject(-1.0, cfg_d8, err_negative_weight)!
	// Non-finite weights (NaN, +Inf, -Inf) -> err_nan_or_inf
	check_weight_reject(math.nan(), cfg01, err_nan_or_inf)!
	check_weight_reject(math.inf(1), cfg01, err_nan_or_inf)!
	check_weight_reject(math.inf(-1), cfg01, err_nan_or_inf)!
	check_weight_reject(math.nan(), cfg_d8, err_nan_or_inf)!
	check_weight_reject(math.inf(-1), cfg_d8, err_nan_or_inf)!
	// Non-integer weights -> err_invalid_weight
	check_weight_reject(0.5, cfg01, err_invalid_weight)!
	check_weight_reject(1.25, cfg_d8, err_invalid_weight)!
	// Out-of-range integer weights (> 1 / > max_weight / huge finite float) -> err_invalid_weight
	check_weight_reject(2.0, cfg01, err_invalid_weight)!
	check_weight_reject(9.0, cfg_d8, err_invalid_weight)!
	check_weight_reject(1.0, cfg_d0, err_invalid_weight)!
	check_weight_reject(1e300, cfg_d8, err_invalid_weight)!

	// Exact integer distance overflow boundaries (2^53 and max_i64)
	assert (checked_add_exact_dist(max_exact_integer_distance - 1, 1, max_exact_integer_distance)!) == max_exact_integer_distance
	assert (checked_add_exact_dist(max_exact_integer_distance, 0, max_exact_integer_distance)!) == max_exact_integer_distance
	if _ := checked_add_exact_dist(max_exact_integer_distance, 1, max_exact_integer_distance) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := checked_add_exact_dist(max_i64, 1, max_exact_integer_distance) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := checked_add_exact_dist(max_exact_integer_distance - 5, 6, max_exact_integer_distance) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Disconnected invalid weight still fails closed even on s == t, and mixed-invalid precedence holds
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	bcfg_mix := GraphBuilderConfig{
		node_count:       4
		max_edges:        8
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .propagate
	}
	mut bm := new_graph_builder(bcfg_mix)!
	defer {
		bm.destroy()
	}
	// Component 0->1 valid, disconnected 2->3 has fractional 0.5 -> s==t query (0->0) must reject
	bm.add_edge(0, 1, 1.0)!
	bm.add_edge(2, 3, 0.5)!
	mut gm_frac := bm.build()!
	defer {
		gm_frac.destroy()
	}
	if mut _ := gm_frac.shortest_path(&bg, gm_frac.node(0)!, gm_frac.node(0)!, cfg01) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_weight
		errors.destroy_error(err)
	}
	if mut _ := gm_frac.shortest_path(&bg, gm_frac.node(0)!, gm_frac.node(0)!, cfg_d8) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_weight
		errors.destroy_error(err)
	}
	// Mixed -1.0 + 0.5 -> err_negative_weight takes precedence over err_invalid_weight
	bm.add_edge(1, 0, -1.0)!
	mut gm_neg := bm.build()!
	defer {
		gm_neg.destroy()
	}
	if mut _ := gm_neg.shortest_path(&bg, gm_neg.node(0)!, gm_neg.node(0)!, cfg_d8) {
		assert false
	} else {
		assert errors.code_of(err) == err_negative_weight
		errors.destroy_error(err)
	}
	// Mixed -Inf + -1.0 + 0.5 -> err_nan_or_inf takes precedence over err_negative_weight
	bm.add_edge(3, 2, math.inf(-1))!
	mut gm_inf := bm.build()!
	defer {
		gm_inf.destroy()
	}
	if mut _ := gm_inf.shortest_path(&bg, gm_inf.node(0)!, gm_inf.node(0)!, cfg_d8) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn test_dial_buckets_wrap_around_w0_and_decrease_key() ! {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	// W = 0 graph with 0-cycle and unreachable vertex
	mut b0 := new_graph_builder(strict_directed_builder_config(4, 6)!)!
	defer {
		b0.destroy()
	}
	b0.add_edge(0, 1, 0.0)!
	b0.add_edge(1, 2, 0.0)!
	b0.add_edge(2, 0, 0.0)!
	mut g0 := b0.build()!
	defer {
		g0.destroy()
	}
	cfg_w0 := strict_dial_config(0)!
	mut p0 := g0.shortest_path(&bg, g0.node(0)!, g0.node(2)!, cfg_w0)!
	assert p0.is_reachable() && p0.algorithm() == .dial_buckets && p0.total_cost()! == 0.0
	p0.destroy()
	mut p0u := g0.shortest_path(&bg, g0.node(0)!, g0.node(3)!, cfg_w0)!
	assert !p0u.is_reachable()
	p0u.destroy()

	// W = 3 chain with > 8 circular wraps + all 4 intrusive bucket unlink positions:
	// Bucket 3 receives 1,2,3 (head->tail: 3->2->1):
	//   - node 4 (dist 1) relaxes ONLY 2 (middle unlink -> leaves 3->1)
	//   - node 2 (dist 2) relaxes ONLY 3 (head unlink -> leaves singleton 1)
	//   - node 3 (dist 2) relaxes ONLY 1 (singleton unlink -> bucket 3 empty)
	// Bucket 3 also receives 6,7,8 (head->tail: 8->7->6->3->2->1):
	//   - node 4 (dist 1) also relaxes 6 (tail of 8->7->6 sublist / middle of overall bucket 3)
	mut b := new_graph_builder(GraphBuilderConfig{
		node_count:       18
		max_edges:        40
		directedness:     .directed
		duplicate_policy: .allow_parallel
		self_loop_policy: .allow
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	})!
	defer {
		b.destroy()
	}
	// Group A in bucket 3: CSR visits neighbors 1, 2, 3 in ascending order -> list is 3->2->1
	b.add_edge(0, 1, 3.0)!
	b.add_edge(0, 2, 3.0)!
	b.add_edge(0, 3, 3.0)!
	// Node 4 at dist 1 unlinks middle (2); then 2 (dist 2) unlinks head (3); then 3 unlinks singleton (1)
	b.add_edge(0, 4, 1.0)!
	b.add_edge(4, 2, 1.0)!
	b.add_edge(2, 3, 0.0)!
	b.add_edge(3, 1, 0.0)!
	// Group B in bucket 2 (after 1,2,3 settle): 1 -> 6,7,8 (w=3 -> bucket 1: 8->7->6),
	// and 1 -> 5 (w=1 -> dist 3) unlinks tail (6) from bucket 1
	b.add_edge(1, 6, 3.0)!
	b.add_edge(1, 7, 3.0)!
	b.add_edge(1, 8, 3.0)!
	b.add_edge(1, 5, 1.0)!
	b.add_edge(5, 6, 1.0)!
	// Long tail 6 -> 9 -> 10 -> ... -> 17 with weight 3 each (multi-wrap >> W+1 = 4)
	b.add_edge(6, 9, 3.0)!
	b.add_edge(6, 9, 2.0)! // parallel better edge
	b.add_edge(9, 9, 0.0)! // self-loop
	for i := 9; i < 17; i++ {
		b.add_edge(i, i + 1, 3.0)!
	}
	mut g := b.build()!
	defer {
		g.destroy()
	}
	n0 := g.node(0)!
	n17 := g.node(17)!
	mut pd := g.shortest_path(&bg, n0, n17, strict_dial_config(3)!)!
	mut pk := g.shortest_path(&bg, n0, n17, strict_dijkstra_config())!
	assert pd.is_reachable() && pk.is_reachable()
	assert pd.total_cost()! == pk.total_cost()!
	assert pd.total_cost()! == 30.0
	pd.destroy()
	pd.destroy()
	pk.destroy()

	// Execute at hard cap W = max_dial_bucket_weight (65536) with multi-wrap (> W+1)
	mut bmax := new_graph_builder(strict_directed_builder_config(4, 4)!)!
	defer {
		bmax.destroy()
	}
	bmax.add_edge(0, 1, f64(max_dial_bucket_weight))!
	bmax.add_edge(1, 2, f64(max_dial_bucket_weight))!
	bmax.add_edge(2, 3, 1.0)!
	mut gmax := bmax.build()!
	defer {
		gmax.destroy()
	}
	mut pmax := gmax.shortest_path(&bg, gmax.node(0)!, gmax.node(3)!, strict_dial_config(max_dial_bucket_weight)!)!
	mut pmax_ref := gmax.shortest_path(&bg, gmax.node(0)!, gmax.node(3)!, strict_dijkstra_config())!
	assert pmax.is_reachable() && pmax.total_cost()! == pmax_ref.total_cost()!
	assert pmax.total_cost()! == f64(2 * max_dial_bucket_weight + 1)
	pmax.destroy()
	pmax_ref.destroy()

	// max_relaxations & cancellation on Dial
	lim_cfg := ShortestPathConfig{
		algorithm:       .dial_buckets
		max_relaxations: resources.finite_limit(3)
		max_weight:      3
	}
	if mut _ := g.shortest_path(&bg, n0, n17, lim_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2)!
	ch.cancel()
	if mut _ := g.shortest_path(&cctx, n0, n17, strict_dial_config(3)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	ch.close()
	cctx.destroy()
}

fn test_direction_optimizing_bfs_config_and_fail_closed() ! {
	// Zero-value and non-positive BfsDirectionConfig rejected
	if _ := (BfsDirectionConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	bad_alpha := BfsDirectionConfig{
		alpha:           0
		beta:            24
		max_relaxations: resources.unlimited_limit()
	}
	if _ := bad_alpha.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	bad_beta := BfsDirectionConfig{
		alpha:           14
		beta:            -1
		max_relaxations: resources.unlimited_limit()
	}
	if _ := bad_beta.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	bad_lim := BfsDirectionConfig{
		alpha: 14
		beta:  24
	}
	if _ := bad_lim.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// ShortestPathConfig validation for .bfs_direction_optimizing and non-DO algorithms
	missing_ab := ShortestPathConfig{
		algorithm:       .bfs_direction_optimizing
		max_relaxations: resources.unlimited_limit()
	}
	if _ := missing_ab.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := strict_bfs_direction_optimizing_config_with(0, 24, resources.unlimited_limit()) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	bad_other := ShortestPathConfig{
		algorithm:       .bfs_unweighted
		max_relaxations: resources.unlimited_limit()
		bfs_alpha:       14
	}
	if _ := bad_other.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// Uninitialized ReverseIndex & cross-graph ReverseIndex fail closed
	mut z_rev := ReverseIndex{}
	assert !z_rev.is_valid()
	assert z_rev.graph_id() == 0 && z_rev.version() == 0 && z_rev.node_count() == 0
	if _ := z_rev.in_degree(NodeId{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z_rev.destroy()
	z_rev.destroy()

	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	mut b := new_graph_builder(strict_directed_builder_config(3, 4)!)!
	defer {
		b.destroy()
	}
	b.add_edge(0, 1, 1.0)!
	b.add_edge(1, 2, 1.0)!
	mut g1 := b.build()!
	mut g2 := b.build()!
	mut rev2 := g2.build_reverse_index(&bg)!
	defer {
		g1.destroy()
		g2.destroy()
		rev2.destroy()
	}
	assert rev2.is_valid() && rev2.graph_id() == g2.id() && rev2.version() == g2.version()
	assert (rev2.in_degree(g2.node(2)!)!) == 1
	assert (rev2.in_degree(g2.node(0)!)!) == 0
	if _ := rev2.in_degree(g1.node(0)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}
	mut dst := [-9, -9, -9]
	defer {
		unsafe { dst.free() }
	}
	if _ := g1.bfs_distances_direction_optimizing_with_reverse_into(&bg, g1.node(0)!,
		&rev2, mut dst, strict_direction_optimizing_bfs_config())
	{
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}
	if _ := g1.bfs_distances_direction_optimizing_with_reverse_into(&bg, g1.node(0)!,
		&z_rev, mut dst, strict_direction_optimizing_bfs_config())
	{
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if mut _ := g1.shortest_path_with_reverse(&bg, g1.node(0)!, g1.node(2)!, &rev2, strict_bfs_direction_optimizing_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_cross_graph_node
		errors.destroy_error(err)
	}
	// Wrong dst length rejected atomically
	mut small_dst := [-7, -7]
	defer {
		unsafe { small_dst.free() }
	}
	if _ := g1.bfs_distances_direction_optimizing_into(&bg, g1.node(0)!, mut small_dst,
		strict_direction_optimizing_bfs_config())
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert small_dst[0] == -7 && small_dst[1] == -7
}

fn test_direction_optimizing_bfs_switching_predecessor_budget_and_cancel() ! {
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	// Layered dense hub graph triggering TD -> BU -> TD:
	// 0 -> {1..10} (dense clique among 1..10), and {1..10} -> {11..20}, and 20 -> 21 (shrink back to TD).
	// Vertex 22 is isolated (unreachable).
	n := 23
	mut bu := new_graph_builder(strict_undirected_builder_config(n, 400)!)!
	mut bd := new_graph_builder(strict_directed_builder_config(n, 400)!)!
	defer {
		bu.destroy()
		bd.destroy()
	}
	for u := 1; u <= 10; u++ {
		bu.add_edge(0, u, 1.0)!
		bd.add_edge(0, u, 1.0)!
	}
	for u := 1; u <= 10; u++ {
		for v := u + 1; v <= 10; v++ {
			bu.add_edge(u, v, 1.0)!
			bd.add_edge(u, v, 1.0)!
			bd.add_edge(v, u, 1.0)!
		}
		for w := 11; w <= 20; w++ {
			bu.add_edge(u, w, 1.0)!
			bd.add_edge(u, w, 1.0)!
		}
	}
	bu.add_edge(20, 21, 1.0)!
	bd.add_edge(20, 21, 1.0)!
	mut gu := bu.build()!
	mut gd := bd.build()!
	mut rev_d := gd.build_reverse_index(&bg)!
	defer {
		gu.destroy()
		gd.destroy()
		rev_d.destroy()
	}

	mut fr := new_frontier(n, n)!
	mut d_td := []int{len: n, init: -1}
	mut d_do := []int{len: n, init: -1}
	mut d_dir_lazy := []int{len: n, init: -1}
	mut d_dir_rev := []int{len: n, init: -1}
	defer {
		fr.destroy()
		unsafe {
			d_td.free()
			d_do.free()
			d_dir_lazy.free()
			d_dir_rev.free()
		}
	}
	dcfg := BfsDirectionConfig{
		alpha:           2
		beta:            4
		max_relaxations: resources.unlimited_limit()
	}
	reached_u := gu.bfs_distances_into(&bg, gu.node(0)!, mut fr, mut d_td)!
	rep_u := gu.bfs_distances_direction_optimizing_into(&bg, gu.node(0)!, mut d_do, dcfg)!
	assert reached_u == 22 && rep_u.reached_count == 22
	assert rep_u.top_down_levels > 0 && rep_u.bottom_up_levels > 0
	for i := 0; i < n; i++ {
		assert d_do[i] == d_td[i]
	}
	assert d_do[22] == -1

	// Directed: both lazy reverse build and explicit ReverseIndex match top-down identically
	reached_d := gd.bfs_distances_into(&bg, gd.node(0)!, mut fr, mut d_td)!
	rep_dl := gd.bfs_distances_direction_optimizing_into(&bg, gd.node(0)!, mut d_dir_lazy,
		dcfg)!
	rep_dr := gd.bfs_distances_direction_optimizing_with_reverse_into(&bg, gd.node(0)!,
		&rev_d, mut d_dir_rev, dcfg)!
	assert reached_d == 22 && rep_dl.reached_count == 22 && rep_dr.reached_count == 22
	assert rep_dl.bottom_up_levels > 0 && rep_dr.bottom_up_levels > 0
	assert rep_dl.inspected_edges == rep_dr.inspected_edges
	// Bottom-up skips intra-clique and redundant layer edges!
	mut td_edges_d := u64(0)
	for i := 0; i < n; i++ {
		if d_td[i] != -1 {
			td_edges_d += u64(gd.out_degree(gd.node(i)!)!)
		}
	}
	assert rep_dr.inspected_edges < td_edges_d
	for i := 0; i < n; i++ {
		assert d_dir_lazy[i] == d_td[i]
		assert d_dir_rev[i] == d_td[i]
	}

	// Deterministic minimum-index predecessor in bottom-up phase:
	// Node 15 has incoming neighbors 1..10 all at level 1 -> must pick parent 1!
	sp_cfg := strict_bfs_direction_optimizing_config_with(2, 4, resources.unlimited_limit())!
	mut p_u := gu.shortest_path(&bg, gu.node(0)!, gu.node(15)!, sp_cfg)!
	mut p_d := gd.shortest_path_with_reverse(&bg, gd.node(0)!, gd.node(15)!, &rev_d, sp_cfg)!
	defer {
		p_u.destroy()
		p_d.destroy()
	}
	assert p_u.is_reachable() && p_u.algorithm() == .bfs_direction_optimizing
	assert p_u.total_cost()! == 2.0 && p_u.len() == 3
	assert (p_u.node_at(0)!).index() == 0 && (p_u.node_at(1)!).index() == 1
		&& (p_u.node_at(2)!).index() == 15
	assert p_d.is_reachable() && p_d.total_cost()! == 2.0 && (p_d.node_at(1)!).index() == 1

	// Source == target and unreachable target
	mut p_self := gu.shortest_path(&bg, gu.node(0)!, gu.node(0)!, sp_cfg)!
	assert p_self.is_reachable() && p_self.total_cost()! == 0.0 && p_self.len() == 1
		&& p_self.relaxed_edges() == 0
	p_self.destroy()
	mut p_unr := gu.shortest_path(&bg, gu.node(0)!, gu.node(22)!, sp_cfg)!
	assert !p_unr.is_reachable()
	p_unr.destroy()

	// Exact max_relaxations boundary & error atomicity on dst
	// Independent exact enumeration on directed layered graph `gd` (target 21, alpha=2, beta=4):
	// Level 0 (TD): node 0 inspects 10 outgoing edges -> frontier {1..10}, mf=190, mu=1 -> switches to BU.
	// Level 1 (BU): probe target 21 (1 edge: 20->21, miss) + nodes 11..20 (1 edge each: 1->w, hit = 10 edges) = 11 edges.
	// Level 2 (BU): probe target 21 (1 edge: 20->21, hit!) = 1 edge.
	// Total independent exact inspection count = 10 + 11 + 1 = 22!
	exact_sp_22 := strict_bfs_direction_optimizing_config_with(2, 4, resources.finite_limit(22))!
	tight_sp_21 := strict_bfs_direction_optimizing_config_with(2, 4, resources.finite_limit(21))!
	mut p22_lazy := gd.shortest_path(&bg, gd.node(0)!, gd.node(21)!, exact_sp_22)!
	mut p22_rev := gd.shortest_path_with_reverse(&bg, gd.node(0)!, gd.node(21)!, &rev_d,
		exact_sp_22)!
	assert p22_lazy.is_reachable() && p22_lazy.total_cost()! == 3.0 && p22_lazy.relaxed_edges() == 22
	assert p22_rev.is_reachable() && p22_rev.total_cost()! == 3.0 && p22_rev.relaxed_edges() == 22
	p22_lazy.destroy()
	p22_rev.destroy()
	if mut _ := gd.shortest_path(&bg, gd.node(0)!, gd.node(21)!, tight_sp_21) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if mut _ := gd.shortest_path_with_reverse(&bg, gd.node(0)!, gd.node(21)!, &rev_d,
		tight_sp_21)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Directed sink diamond (0->1, 0->2, 1->3, 2->3) with alpha=1, beta=4:
	// After level 0, frontier={1,2}, mf=2, mu=0 (unvisited node 3 is a sink).
	// Removing mu>0 switches to BU at level 1, inspecting 1 incoming edge (1->3) -> total 3 edges!
	mut b_dia := new_graph_builder(strict_directed_builder_config(4, 4)!)!
	defer {
		b_dia.destroy()
	}
	b_dia.add_edge(0, 1, 1.0)!
	b_dia.add_edge(0, 2, 1.0)!
	b_dia.add_edge(1, 3, 1.0)!
	b_dia.add_edge(2, 3, 1.0)!
	mut g_dia := b_dia.build()!
	defer {
		g_dia.destroy()
	}
	mut d_dia := [-1, -1, -1, -1]
	defer {
		unsafe { d_dia.free() }
	}
	dia_cfg_ok := BfsDirectionConfig{
		alpha:           1
		beta:            4
		max_relaxations: resources.finite_limit(3)
	}
	rep_dia := g_dia.bfs_distances_direction_optimizing_into(&bg, g_dia.node(0)!, mut d_dia,
		dia_cfg_ok)!
	assert rep_dia.reached_count == 4 && rep_dia.bottom_up_levels == 2
		&& rep_dia.inspected_edges == 3 && d_dia[3] == 2
	dia_cfg_fail := BfsDirectionConfig{
		alpha:           1
		beta:            4
		max_relaxations: resources.finite_limit(2)
	}
	if _ := g_dia.bfs_distances_direction_optimizing_into(&bg, g_dia.node(0)!, mut d_dia,
		dia_cfg_fail)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Inspection counter overflow & limit boundaries
	assert (next_inspected_edge(0, true, 1)!) == 1
	if _ := next_inspected_edge(1, true, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := next_inspected_edge(max_u64, false, 0) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	mut d_atomic := []int{len: n, init: -99}
	defer {
		unsafe { d_atomic.free() }
	}
	exact_lim := BfsDirectionConfig{
		alpha:           2
		beta:            4
		max_relaxations: resources.finite_limit(rep_u.inspected_edges)
	}
	rep_ok := gu.bfs_distances_direction_optimizing_into(&bg, gu.node(0)!, mut d_atomic,
		exact_lim)!
	assert rep_ok.inspected_edges == rep_u.inspected_edges
	for i := 0; i < n; i++ {
		d_atomic[i] = -99
	}
	tight_lim := BfsDirectionConfig{
		alpha:           2
		beta:            4
		max_relaxations: resources.finite_limit(rep_u.inspected_edges - 1)
	}
	if _ := gu.bfs_distances_direction_optimizing_into(&bg, gu.node(0)!, mut d_atomic,
		tight_lim)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert d_atomic[i] == -99
	}
	tight_sp := strict_bfs_direction_optimizing_config_with(2, 4, resources.finite_limit(5))!
	if mut _ := gu.shortest_path(&bg, gu.node(0)!, gu.node(21)!, tight_sp) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Overflow-free extreme alpha = max_int, beta = max_int (UBSan check)
	ext_cfg := BfsDirectionConfig{
		alpha:           max_int
		beta:            max_int
		max_relaxations: resources.unlimited_limit()
	}
	rep_ext := gu.bfs_distances_direction_optimizing_into(&bg, gu.node(0)!, mut d_do,
		ext_cfg)!
	assert rep_ext.reached_count == 22

	// High-diameter chain stays 100% top-down (bottom_up_levels == 0)
	mut bp := new_graph_builder(strict_undirected_builder_config(40, 40)!)!
	defer {
		bp.destroy()
	}
	for i := 0; i < 39; i++ {
		bp.add_edge(i, i + 1, 1.0)!
	}
	mut gp := bp.build()!
	defer {
		gp.destroy()
	}
	mut dp_arr := []int{len: 40, init: -1}
	defer {
		unsafe { dp_arr.free() }
	}
	rep_p := gp.bfs_distances_direction_optimizing_into(&bg, gp.node(0)!, mut dp_arr,
		strict_direction_optimizing_bfs_config())!
	assert rep_p.reached_count == 40 && rep_p.bottom_up_levels == 0 && dp_arr[39] == 39

	// Cooperative cancellation & deadline
	mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2)!
	ch.cancel()
	if _ := gu.bfs_distances_direction_optimizing_into(&cctx, gu.node(0)!, mut d_atomic,
		dcfg)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	if mut _ := gd.build_reverse_index(&cctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	ch.close()
	cctx.destroy()

	mut dctx, mut dh := bctx.with_deadline_bounded(mut bg, 1, 2, 2)!
	if mut _ := gu.shortest_path(&dctx, gu.node(0)!, gu.node(21)!, sp_cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	dh.close()
	dctx.destroy()
}
