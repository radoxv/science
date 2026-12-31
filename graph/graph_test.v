module graph

import base.context as bctx
import base.errors
import base.resources
import math
import sync.stdatomic
import time

struct ConcurrentGraph {
mut:
	graph CsrGraph
	ready u64
}

fn check_concurrent_bfs(g &CsrGraph, source int) !bool {
	mut ctx := bctx.background()
	defer {
		ctx.destroy()
	}
	mut frontier := new_frontier(4, 4)!
	defer {
		frontier.destroy()
	}
	mut scratch := []int{len: 4}
	mut dst := []int{len: 4}
	defer {
		unsafe {
			scratch.free()
			dst.free()
		}
	}
	node := g.node(source)!
	for _ in 0 .. 64 {
		count := g.bfs_distances_into_with_scratch(&ctx, node, mut frontier, mut scratch, mut dst)!
		if count != 3 - source || dst[3] != -1 {
			return false
		}
		for i in 0 .. 3 {
			if dst[i] != (if i < source { -1 } else { i - source }) {
				return false
			}
		}
	}
	return true
}

fn concurrent_bfs(state &ConcurrentGraph, source int) bool {
	stdatomic.add_u64(&state.ready, 1)
	for stdatomic.load_u64(&state.ready) != 2 {
		time.sleep(time.microsecond)
	}
	return check_concurrent_bfs(&state.graph, source) or {
		errors.destroy_error(err)
		false
	}
}

fn test_concurrent_bfs_reads_shared_graph_with_private_workspaces() ! {
	mut builder := new_graph_builder(strict_directed_builder_config(4, 2)!)!
	defer {
		builder.destroy()
	}
	builder.add_edge(0, 1, 1.0)!
	builder.add_edge(1, 2, 1.0)!
	mut state := &ConcurrentGraph{
		graph: builder.build()!
	}
	a := spawn concurrent_bfs(state, 0)
	b := spawn concurrent_bfs(state, 1)
	ok_a := a.wait()
	ok_b := b.wait()
	state.graph.destroy()
	unsafe { free(state) }
	assert ok_a && ok_b
}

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

fn test_bfs_distances_with_scratch_and_in_place() ! {
	cfg := strict_directed_builder_config(5, 5)!
	mut b := new_graph_builder(cfg)!
	defer {
		b.destroy()
	}
	b.add_edge(0, 1, 1.0)!
	b.add_edge(0, 2, 1.0)!
	b.add_edge(1, 3, 1.0)!
	b.add_edge(0, 3, 1.0)!
	// Node 4 is unreachable from 0..3.
	mut g := b.build()!
	defer {
		g.destroy()
	}
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	n0 := g.node(0)!
	n1 := g.node(1)!

	mut f_small := new_frontier(5, 2)!
	defer {
		f_small.destroy()
	}
	mut f_ok := new_frontier(5, 5)!
	defer {
		f_ok.destroy()
	}
	mut f_narrow := new_frontier(4, 4)!
	defer {
		f_narrow.destroy()
	}

	mut scratch := [7, 7, 7, 7, 7]
	defer {
		unsafe { scratch.free() }
	}
	mut dst := [-9, -9, -9, -9, -9]
	defer {
		unsafe { dst.free() }
	}
	mut ref_dst := [-9, -9, -9, -9, -9]
	defer {
		unsafe { ref_dst.free() }
	}

	// Reject mismatched scratch length atomically
	mut bad_scratch := [1, 2, 3]
	defer {
		unsafe { bad_scratch.free() }
	}
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut bad_scratch, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9

	// Reject aliasing between scratch and dst atomically (identical + partial both directions)
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut dst, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9

	mut shared_buf := []int{len: 10, init: -9}
	defer {
		unsafe { shared_buf.free() }
	}
	mut view_lo := unsafe { shared_buf[0..5] }
	mut view_mid := unsafe { shared_buf[1..6] }
	mut view_hi := unsafe { shared_buf[5..10] }
	// scratch starts inside dst
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut view_mid, mut view_lo) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	assert shared_buf[0] == -9 && shared_buf[4] == -9
	// dst starts inside scratch
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut view_lo, mut view_mid) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	assert shared_buf[1] == -9 && shared_buf[5] == -9
	// adjacent non-overlapping sub-slices must succeed
	r_adj := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut view_lo, mut view_hi)!
	assert r_adj == 4
	assert view_hi[0] == 0 && view_hi[1] == 1 && view_hi[2] == 1 && view_hi[3] == 1
		&& view_hi[4] == -1

	// Reject frontier max_nodes < node_count atomically
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_narrow, mut scratch, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9

	// Overflow atomicity: dst stays sentinel and frontier is cleared
	if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut f_small, mut scratch, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9
	assert f_small.is_empty()

	// Pre-canceled context atomicity
	mut cctx, mut cancel_h := bctx.with_cancel_bounded(mut bg, 2, 2)!
	defer {
		cancel_h.close()
		cctx.destroy()
	}
	cancel_h.cancel()
	if _ := g.bfs_distances_into_with_scratch(&cctx, n0, mut f_ok, mut scratch, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9

	// Parity vs bfs_distances_into across repeated calls (verifies scratch reset)
	r0_ref := g.bfs_distances_into(&bg, n0, mut f_ok, mut ref_dst)!
	r0_s := g.bfs_distances_into_with_scratch(&bg, n0, mut f_ok, mut scratch, mut dst)!
	assert r0_s == r0_ref
	assert r0_s == 4
	assert dst == ref_dst
	assert dst[0] == 0 && dst[1] == 1 && dst[2] == 1 && dst[3] == 1 && dst[4] == -1

	r1_ref := g.bfs_distances_into(&bg, n1, mut f_ok, mut ref_dst)!
	r1_s := g.bfs_distances_into_with_scratch(&bg, n1, mut f_ok, mut scratch, mut dst)!
	assert r1_s == r1_ref
	assert r1_s == 2
	assert dst == ref_dst
	assert dst[0] == -1 && dst[1] == 0 && dst[2] == -1 && dst[3] == 1 && dst[4] == -1

	// bfs_distances_in_place validation leaves dst unchanged; overflow clears frontier
	mut ip_dst := [-5, -5, -5, -5, -5]
	defer {
		unsafe { ip_dst.free() }
	}
	if _ := g.bfs_distances_in_place(&cctx, n0, mut f_ok, mut ip_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	assert ip_dst[0] == -5 && ip_dst[1] == -5 && ip_dst[2] == -5 && ip_dst[3] == -5
		&& ip_dst[4] == -5
	if _ := g.bfs_distances_in_place(&bg, n0, mut f_small, mut ip_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert f_small.is_empty()

	// bfs_distances_in_place parity across repeated calls
	r0_ip := g.bfs_distances_in_place(&bg, n0, mut f_ok, mut ip_dst)!
	assert r0_ip == 4
	assert ip_dst[0] == 0 && ip_dst[1] == 1 && ip_dst[2] == 1 && ip_dst[3] == 1 && ip_dst[4] == -1
	r1_ip := g.bfs_distances_in_place(&bg, n1, mut f_ok, mut ip_dst)!
	assert r1_ip == 2
	assert ip_dst[0] == -1 && ip_dst[1] == 0 && ip_dst[2] == -1 && ip_dst[3] == 1 && ip_dst[4] == -1
}

struct BfsStepClock {
mut:
	ticks u64
}

fn bfs_step_clock_now(ptr voidptr) u64 {
	mut c := unsafe { &BfsStepClock(ptr) }
	c.ticks++
	return c.ticks
}

fn test_bfs_mid_traversal_cancel_clears_frontier() ! {
	cfg := strict_directed_builder_config(5, 4)!
	mut b := new_graph_builder(cfg)!
	defer {
		b.destroy()
	}
	// Star from node 0 to 1, 2, 3, 4 so popping 0 fills the frontier before popping 1.
	b.add_edge(0, 1, 1.0)!
	b.add_edge(0, 2, 1.0)!
	b.add_edge(0, 3, 1.0)!
	b.add_edge(0, 4, 1.0)!
	mut g := b.build()!
	defer {
		g.destroy()
	}
	n0 := g.node(0)!
	mut fr := new_frontier(5, 5)!
	defer {
		fr.destroy()
	}
	mut scratch := [7, 7, 7, 7, 7]
	defer {
		unsafe { scratch.free() }
	}
	mut dst := [-9, -9, -9, -9, -9]
	defer {
		unsafe { dst.free() }
	}

	mut clk := BfsStepClock{}
	src := bctx.new_monotonic_source(bfs_step_clock_now, voidptr(&clk), 77)!
	mut root := bctx.background_with_clock(src)!
	defer {
		root.destroy()
	}
	mut dctx, mut cancel_h := bctx.with_deadline_bounded(mut root, 3, 2, 2)!
	defer {
		cancel_h.close()
		dctx.destroy()
	}

	// Reset ticks so call 1 (entry check) = 1, call 2 (pop 0, pushes 1..4) = 2,
	// call 3 (pop 1 while 2..4 remain queued) = 3 >= deadline 3.
	clk.ticks = 0
	if _ := g.bfs_distances_into_with_scratch(&dctx, n0, mut fr, mut scratch, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	assert fr.is_empty()
	assert dst[0] == -9 && dst[1] == -9 && dst[2] == -9 && dst[3] == -9 && dst[4] == -9

	// Same check on bfs_distances_in_place with a fresh context: frontier is cleared on mid-traversal cancel.
	mut clk2 := BfsStepClock{}
	src2 := bctx.new_monotonic_source(bfs_step_clock_now, voidptr(&clk2), 78)!
	mut root2 := bctx.background_with_clock(src2)!
	defer {
		root2.destroy()
	}
	mut dctx2, mut cancel_h2 := bctx.with_deadline_bounded(mut root2, 3, 2, 2)!
	defer {
		cancel_h2.close()
		dctx2.destroy()
	}
	clk2.ticks = 0
	if _ := g.bfs_distances_in_place(&dctx2, n0, mut fr, mut scratch) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	assert fr.is_empty()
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

fn test_hardening_max_int_nodes_overflow() ! {
	// Building a graph with node_count == max_int must fail closed with err_overflow
	// instead of wrapping n + 1 into a negative allocation size.
	cfg_max := strict_directed_builder_config(max_int, 1)!
	mut gb_max := new_graph_builder(cfg_max)!
	defer {
		gb_max.destroy()
	}
	if mut g := gb_max.build() {
		g.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn test_hardening_nan_edge_sort_keep_min_weight() ! {
	// compare_edges must enforce a strict weak ordering even with NaN weights under .propagate,
	// so keep_min_weight deterministically selects the minimum finite weight (1.0) regardless
	// of insertion order.
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	cfg_nan := GraphBuilderConfig{
		node_count:       2
		max_edges:        8
		directedness:     .directed
		duplicate_policy: .keep_min_weight
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .propagate
	}
	mut gb1 := new_graph_builder(cfg_nan)!
	defer {
		gb1.destroy()
	}
	gb1.add_edge(0, 1, 5.0)!
	gb1.add_edge(0, 1, math.nan())!
	gb1.add_edge(0, 1, 1.0)!
	mut g1 := gb1.build()!
	defer {
		g1.destroy()
	}
	mut p1 := g1.shortest_path(&bg, g1.node(0)!, g1.node(1)!, strict_dijkstra_config())!
	defer {
		p1.destroy()
	}
	assert p1.is_reachable() && p1.total_cost()! == 1.0

	mut gb2 := new_graph_builder(cfg_nan)!
	defer {
		gb2.destroy()
	}
	gb2.add_edge(0, 1, math.nan())!
	gb2.add_edge(0, 1, 5.0)!
	gb2.add_edge(0, 1, 1.0)!
	mut g2 := gb2.build()!
	defer {
		g2.destroy()
	}
	mut p2 := g2.shortest_path(&bg, g2.node(0)!, g2.node(1)!, strict_dijkstra_config())!
	defer {
		p2.destroy()
	}
	assert p2.is_reachable() && p2.total_cost()! == 1.0
}

fn test_hardening_workspace_byte_overflow_and_masked_neg_cycle() ! {
	// H3: huge node_count with 1 edge must fail closed with err_overflow before allocating off_tmp.
	cfg_huge := GraphBuilderConfig{
		node_count:       int(u64(1) << 60)
		max_edges:        1
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .allow
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	mut gb_huge := new_graph_builder(cfg_huge)!
	defer {
		gb_huge.destroy()
	}
	gb_huge.add_edge(0, 0, 1.0)!
	if mut g := gb_huge.build() {
		g.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// H6: Bellman-Ford must detect source-reachable negative cycles even when preceded by
	// a huge positive edge (1e20) that rounds 1e20 - 1 back to 1e20 in binary64.
	mut bg := bctx.background()
	defer {
		bg.destroy()
	}
	cfg_loop := GraphBuilderConfig{
		node_count:       2
		max_edges:        4
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .allow
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_loop := new_graph_builder(cfg_loop)!
	defer {
		gb_loop.destroy()
	}
	gb_loop.add_edge(0, 1, 1e20)!
	gb_loop.add_edge(1, 1, -1.0)!
	mut g_loop := gb_loop.build()!
	defer {
		g_loop.destroy()
	}
	if mut p := g_loop.shortest_path(&bg, g_loop.node(0)!, g_loop.node(1)!, strict_bellman_ford_config()) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	cfg_cyc := GraphBuilderConfig{
		node_count:       3
		max_edges:        6
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_cyc := new_graph_builder(cfg_cyc)!
	defer {
		gb_cyc.destroy()
	}
	gb_cyc.add_edge(0, 1, 1e20)!
	gb_cyc.add_edge(1, 2, 0.0)!
	gb_cyc.add_edge(2, 1, -1.0)!
	mut g_cyc := gb_cyc.build()!
	defer {
		g_cyc.destroy()
	}
	if mut p := g_cyc.shortest_path(&bg, g_cyc.node(0)!, g_cyc.node(2)!, strict_bellman_ford_config()) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Adv B1 #1: negative incoming prefix (-1e20) must not mask negative cycle in SCC {1, 2}.
	mut gb_neg_pref := new_graph_builder(cfg_cyc)!
	defer {
		gb_neg_pref.destroy()
	}
	gb_neg_pref.add_edge(0, 1, -1e20)!
	gb_neg_pref.add_edge(1, 2, 0.0)!
	gb_neg_pref.add_edge(2, 1, -1.0)!
	mut g_neg_pref := gb_neg_pref.build()!
	defer {
		g_neg_pref.destroy()
	}
	if mut p := g_neg_pref.shortest_path(&bg, g_neg_pref.node(0)!, g_neg_pref.node(2)!,
		strict_bellman_ford_config())
	{
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Adv B1 #2: huge incoming prefix (1e300) must not down-shift tiny negative cycle (-1e-200) in SCC {1, 2}.
	mut gb_huge_pref := new_graph_builder(cfg_cyc)!
	defer {
		gb_huge_pref.destroy()
	}
	gb_huge_pref.add_edge(0, 1, 1e300)!
	gb_huge_pref.add_edge(1, 2, 0.0)!
	gb_huge_pref.add_edge(2, 1, -1e-200)!
	mut g_huge_pref := gb_huge_pref.build()!
	defer {
		g_huge_pref.destroy()
	}
	if mut p := g_huge_pref.shortest_path(&bg, g_huge_pref.node(0)!, g_huge_pref.node(2)!,
		strict_bellman_ford_config())
	{
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Adv B1 #3 (intra-SCC 106-bit cancellation): 1->2 (-1e20), 2->3 (+1e20), 3->1 (-1.0) -> err_negative_cycle.
	cfg_4 := GraphBuilderConfig{
		node_count:       4
		max_edges:        8
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_dd := new_graph_builder(cfg_4)!
	defer {
		gb_dd.destroy()
	}
	gb_dd.add_edge(0, 1, 0.0)!
	gb_dd.add_edge(1, 2, -1e20)!
	gb_dd.add_edge(2, 3, 1e20)!
	gb_dd.add_edge(3, 1, -1.0)!
	mut g_dd := gb_dd.build()!
	defer {
		g_dd.destroy()
	}
	if mut p := g_dd.shortest_path(&bg, g_dd.node(0)!, g_dd.node(3)!, strict_bellman_ford_config()) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Exact Shewchuk SCC check: positive cycle (1e300 + (-1e-200) > 0) is exact and NOT a negative cycle or overflow.
	mut gb_pos_dyn := new_graph_builder(cfg_cyc)!
	defer {
		gb_pos_dyn.destroy()
	}
	gb_pos_dyn.add_edge(0, 1, 0.0)!
	gb_pos_dyn.add_edge(1, 2, 1e300)!
	gb_pos_dyn.add_edge(2, 1, -1e-200)!
	mut g_pos_dyn := gb_pos_dyn.build()!
	defer {
		g_pos_dyn.destroy()
	}
	mut p_pos_dyn := g_pos_dyn.shortest_path(&bg, g_pos_dyn.node(0)!, g_pos_dyn.node(2)!,
		strict_bellman_ford_config())!
	defer {
		p_pos_dyn.destroy()
	}
	assert p_pos_dyn.is_reachable() && p_pos_dyn.total_cost()! == 1e300

	// Adv R3 B1: 3-scale intra-SCC negative cycle (-2^120, -2^60, 0, +2^121, -1) detected via Shewchuk expansion.
	mut gb_3scale := new_graph_builder(cfg_4)!
	defer {
		gb_3scale.destroy()
	}
	gb_3scale.add_edge(0, 1, -math.ldexp(1.0, 120))!
	gb_3scale.add_edge(1, 2, -math.ldexp(1.0, 60))!
	gb_3scale.add_edge(2, 3, 0.0)!
	gb_3scale.add_edge(3, 0, math.ldexp(1.0, 121))!
	gb_3scale.add_edge(3, 2, -1.0)!
	mut g_3scale := gb_3scale.build()!
	defer {
		g_3scale.destroy()
	}
	if mut p := g_3scale.shortest_path(&bg, g_3scale.node(0)!, g_3scale.node(3)!, strict_bellman_ford_config()) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_negative_cycle
		errors.destroy_error(err)
	}

	// Adv R3 H2: exact zero-weight cycle (2->1: 1, 1->0: +2^60, 0->1: -2^60) must NOT falsely report err_negative_cycle.
	mut gb_zcyc := new_graph_builder(cfg_cyc)!
	defer {
		gb_zcyc.destroy()
	}
	gb_zcyc.add_edge(2, 1, 1.0)!
	gb_zcyc.add_edge(1, 0, math.ldexp(1.0, 60))!
	gb_zcyc.add_edge(0, 1, -math.ldexp(1.0, 60))!
	mut g_zcyc := gb_zcyc.build()!
	defer {
		g_zcyc.destroy()
	}
	mut p_zcyc := g_zcyc.shortest_path(&bg, g_zcyc.node(2)!, g_zcyc.node(1)!, strict_bellman_ford_config())!
	defer {
		p_zcyc.destroy()
	}
	assert p_zcyc.is_reachable() && p_zcyc.total_cost()! == 1.0

	// Rev R3 L2: zero-weight cycle with large cancellation (0->2:5, 2->5:4, 5->3:-1e20, 3->1:0, 1->5:1e20)
	// must reconstruct exact acyclic path [0, 2, 5] with cost 9.0 (NOT err_unreachable).
	cfg_6 := GraphBuilderConfig{
		node_count:       6
		max_edges:        10
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_rev_l2 := new_graph_builder(cfg_6)!
	defer {
		gb_rev_l2.destroy()
	}
	gb_rev_l2.add_edge(0, 2, 5.0)!
	gb_rev_l2.add_edge(2, 5, 4.0)!
	gb_rev_l2.add_edge(5, 3, -1e20)!
	gb_rev_l2.add_edge(3, 1, 0.0)!
	gb_rev_l2.add_edge(1, 5, 1e20)!
	mut g_rev_l2 := gb_rev_l2.build()!
	defer {
		g_rev_l2.destroy()
	}
	mut p_rev_l2 := g_rev_l2.shortest_path(&bg, g_rev_l2.node(0)!, g_rev_l2.node(5)!,
		strict_bellman_ford_config())!
	defer {
		p_rev_l2.destroy()
	}
	assert p_rev_l2.is_reachable() && p_rev_l2.total_cost()! == 9.0 && p_rev_l2.len() == 3

	// Adv R4 H1: zero-cost cycle corrupting dist[s] (0->1:1, 1->2:2^60, 2->3:-2^60, 3->0:-1)
	// must reconstruct consistent path [0, 1] with exact cost 1.0 (NOT 0.0).
	mut gb_h1 := new_graph_builder(cfg_4)!
	defer {
		gb_h1.destroy()
	}
	gb_h1.add_edge(0, 1, 1.0)!
	gb_h1.add_edge(1, 2, math.ldexp(1.0, 60))!
	gb_h1.add_edge(2, 3, -math.ldexp(1.0, 60))!
	gb_h1.add_edge(3, 0, -1.0)!
	mut g_h1 := gb_h1.build()!
	defer {
		g_h1.destroy()
	}
	mut p_h1 := g_h1.shortest_path(&bg, g_h1.node(0)!, g_h1.node(1)!, strict_bellman_ford_config())!
	defer {
		p_h1.destroy()
	}
	assert p_h1.is_reachable() && p_h1.total_cost()! == 1.0 && p_h1.len() == 2

	// Adv R4 H2: zero-cost cycle with +/-2^1023 weights (0->1:+A, 1->2:-A, 2->3:-A, 3->0:+A)
	// must NOT overflow exact SCC expansion and must return path [0, 1, 2, 3] with cost -A.
	a_max := math.ldexp(1.0, 1023)
	mut gb_h2 := new_graph_builder(cfg_4)!
	defer {
		gb_h2.destroy()
	}
	gb_h2.add_edge(0, 1, a_max)!
	gb_h2.add_edge(1, 2, -a_max)!
	gb_h2.add_edge(2, 3, -a_max)!
	gb_h2.add_edge(3, 0, a_max)!
	mut g_h2 := gb_h2.build()!
	defer {
		g_h2.destroy()
	}
	mut p_h2 := g_h2.shortest_path(&bg, g_h2.node(0)!, g_h2.node(3)!, strict_bellman_ford_config())!
	defer {
		p_h2.destroy()
	}
	assert p_h2.is_reachable() && p_h2.total_cost()! == -a_max && p_h2.len() == 4

	// Adv R5 H1: Bellman-Ford optimality under cancellation (0->1:-1, 0->3:-0.5, 1->2:+2^60, 2->3:-2^60, 3->1:0)
	// must select optimal path [0, 1, 2, 3] with cost -1.0 (NOT suboptimal [0, 3] with cost -0.5).
	mut gb_opt := new_graph_builder(cfg_4)!
	defer {
		gb_opt.destroy()
	}
	gb_opt.add_edge(0, 1, -1.0)!
	gb_opt.add_edge(0, 3, -0.5)!
	gb_opt.add_edge(1, 2, math.ldexp(1.0, 60))!
	gb_opt.add_edge(2, 3, -math.ldexp(1.0, 60))!
	gb_opt.add_edge(3, 1, 0.0)!
	mut g_opt := gb_opt.build()!
	defer {
		g_opt.destroy()
	}
	mut p_opt := g_opt.shortest_path(&bg, g_opt.node(0)!, g_opt.node(3)!, strict_bellman_ford_config())!
	defer {
		p_opt.destroy()
	}
	assert p_opt.is_reachable() && p_opt.total_cost()! == -1.0 && p_opt.len() == 4

	// Adv R5 H2: primary-pass A + A overflow on non-optimal edge (0->1:+A, 0->2:0, 1->2:+A, 2->1:-A)
	// routes into exact two-tier Bellman-Ford and returns [0, 2, 1] with cost -A (NOT err_overflow).
	mut gb_ovf_ok := new_graph_builder(cfg_cyc)!
	defer {
		gb_ovf_ok.destroy()
	}
	gb_ovf_ok.add_edge(0, 1, a_max)!
	gb_ovf_ok.add_edge(0, 2, 0.0)!
	gb_ovf_ok.add_edge(1, 2, a_max)!
	gb_ovf_ok.add_edge(2, 1, -a_max)!
	mut g_ovf_ok := gb_ovf_ok.build()!
	defer {
		g_ovf_ok.destroy()
	}
	mut p_ovf_ok := g_ovf_ok.shortest_path(&bg, g_ovf_ok.node(0)!, g_ovf_ok.node(1)!,
		strict_bellman_ford_config())!
	defer {
		p_ovf_ok.destroy()
	}
	assert p_ovf_ok.is_reachable() && p_ovf_ok.total_cost()! == -a_max && p_ovf_ok.len() == 3

	// Rev R5 M1: ordinary fractional negative-weight chain (0.1, 0.2, -0.3) does NOT trigger
	// spurious exact rerun and passes with exact primary relaxation budget 6.
	mut gb_frac := new_graph_builder(cfg_4)!
	defer {
		gb_frac.destroy()
	}
	gb_frac.add_edge(0, 1, 0.1)!
	gb_frac.add_edge(1, 2, 0.2)!
	gb_frac.add_edge(2, 3, -0.3)!
	mut g_frac := gb_frac.build()!
	defer {
		g_frac.destroy()
	}
	bf_frac_6 := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(6)
	}
	mut p_frac := g_frac.shortest_path(&bg, g_frac.node(0)!, g_frac.node(3)!, bf_frac_6)!
	defer {
		p_frac.destroy()
	}
	assert p_frac.is_reachable() && p_frac.relaxed_edges() == 6 && math.abs(p_frac.total_cost()!) < 1e-15

	// Adv R6 H1: shifted competing path (-4097 vs -4096.5 via +2^60/-2^60) detected by sound
	// running error-bound interval check -> optimal [0, 1, 2, 3] with cost -4097.0.
	mut gb_h1_r6 := new_graph_builder(cfg_4)!
	defer {
		gb_h1_r6.destroy()
	}
	gb_h1_r6.add_edge(0, 1, -4097.0)!
	gb_h1_r6.add_edge(0, 3, -4096.5)!
	gb_h1_r6.add_edge(1, 2, math.ldexp(1.0, 60))!
	gb_h1_r6.add_edge(2, 3, -math.ldexp(1.0, 60))!
	gb_h1_r6.add_edge(3, 1, 0.0)!
	mut g_h1_r6 := gb_h1_r6.build()!
	defer {
		g_h1_r6.destroy()
	}
	mut p_h1_r6 := g_h1_r6.shortest_path(&bg, g_h1_r6.node(0)!, g_h1_r6.node(3)!,
		strict_bellman_ford_config())!
	defer {
		p_h1_r6.destroy()
	}
	assert p_h1_r6.is_reachable() && p_h1_r6.total_cost()! == -4097.0 && p_h1_r6.len() == 4

	// Adv R6 H2: split-boundary cross-tier reduction (0->1:+2^500, 1->0:+1, 1->2:-(2^500-2^447), 2->3:-2^445)
	// returns exact 3 * 2^445 (both via primary pass and directly via exp2_to_f64).
	big_t := math.ldexp(1.0, 500)
	mut gb_h2_r6 := new_graph_builder(cfg_4)!
	defer {
		gb_h2_r6.destroy()
	}
	gb_h2_r6.add_edge(0, 1, big_t)!
	gb_h2_r6.add_edge(1, 0, 1.0)!
	gb_h2_r6.add_edge(1, 2, -(big_t - math.ldexp(1.0, 447)))!
	gb_h2_r6.add_edge(2, 3, -math.ldexp(1.0, 445))!
	mut g_h2_r6 := gb_h2_r6.build()!
	defer {
		g_h2_r6.destroy()
	}
	mut p_h2_r6 := g_h2_r6.shortest_path(&bg, g_h2_r6.node(0)!, g_h2_r6.node(3)!,
		strict_bellman_ford_config())!
	defer {
		p_h2_r6.destroy()
	}
	exp_3 := 3.0 * math.ldexp(1.0, 445)
	assert p_h2_r6.is_reachable() && p_h2_r6.total_cost()! == exp_3
	// Adv R7 M2: genuinely force bellman_ford_exact_fallback so exp2_to_f64 boundary fold
	// is directly exercised (float64 picks [0, 1, 2] of len 3 because -2^445 + 2^500 rounds
	// to 2^500; exact fallback finds [0, 4, 1, 2] of len 4 with exact cost 3 * 2^445).
	cfg_5_neg := GraphBuilderConfig{
		node_count:       5
		max_edges:        10
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_h2_fb := new_graph_builder(cfg_5_neg)!
	defer {
		gb_h2_fb.destroy()
	}
	gb_h2_fb.add_edge(0, 1, big_t)!
	gb_h2_fb.add_edge(0, 4, -math.ldexp(1.0, 445))!
	gb_h2_fb.add_edge(4, 1, big_t)!
	gb_h2_fb.add_edge(1, 2, -(big_t - math.ldexp(1.0, 447)))!
	mut g_h2_fb := gb_h2_fb.build()!
	defer {
		g_h2_fb.destroy()
	}
	mut p_h2_fb := g_h2_fb.shortest_path(&bg, g_h2_fb.node(0)!, g_h2_fb.node(2)!,
		strict_bellman_ford_config())!
	defer {
		p_h2_fb.destroy()
	}
	assert p_h2_fb.is_reachable() && p_h2_fb.len() == 4 && p_h2_fb.total_cost()! == exp_3

	// Adv R7 H1: stale predecessor error bound when dist[1] improves from 0 to -1 after dist[2]=2^60
	// (-1 + 2^60 rounds to 2^60): fresh tree error bound detects overlap and finds [0, 3, 1, 2, 4] cost -1.
	mut gb_r7_h1 := new_graph_builder(cfg_5_neg)!
	defer {
		gb_r7_h1.destroy()
	}
	a60 := math.ldexp(1.0, 60)
	gb_r7_h1.add_edge(0, 1, 0.0)!
	gb_r7_h1.add_edge(0, 3, 0.0)!
	gb_r7_h1.add_edge(0, 4, -0.5)!
	gb_r7_h1.add_edge(1, 2, a60)!
	gb_r7_h1.add_edge(2, 4, -a60)!
	gb_r7_h1.add_edge(3, 1, -1.0)!
	mut g_r7_h1 := gb_r7_h1.build()!
	defer {
		g_r7_h1.destroy()
	}
	mut p_r7_h1 := g_r7_h1.shortest_path(&bg, g_r7_h1.node(0)!, g_r7_h1.node(4)!,
		strict_bellman_ford_config())!
	defer {
		p_r7_h1.destroy()
	}
	assert p_r7_h1.is_reachable() && p_r7_h1.len() == 5 && p_r7_h1.total_cost()! == -1.0

	// Adv R7 H2 & Rev R7 L1: unique path with large cancellation returns exact total cost
	// without charging additional relaxations (0->1:+1, 1->2:+2^60, 2->3:-2^60 -> cost 1.0).
	mut gb_r7_h2 := new_graph_builder(cfg_4)!
	defer {
		gb_r7_h2.destroy()
	}
	gb_r7_h2.add_edge(0, 1, 1.0)!
	gb_r7_h2.add_edge(1, 2, a60)!
	gb_r7_h2.add_edge(2, 3, -a60)!
	mut g_r7_h2 := gb_r7_h2.build()!
	defer {
		g_r7_h2.destroy()
	}
	mut p_r7_h2 := g_r7_h2.shortest_path(&bg, g_r7_h2.node(0)!, g_r7_h2.node(3)!,
		strict_bellman_ford_config())!
	defer {
		p_r7_h2.destroy()
	}
	assert p_r7_h2.is_reachable() && p_r7_h2.total_cost()! == 1.0 && p_r7_h2.relaxed_edges() == 6

	// Adv R7 H3: nonnegative graph where repeated +128 rounds away at 2^60 (exact 2^60+384 vs
	// direct edge 2^60+256) must NOT skip optimality check; selects optimal [0, 4] cost 2^60+256.
	cfg_5_nonneg := GraphBuilderConfig{
		node_count:       5
		max_edges:        10
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .non_negative_only
		nan_policy:       .reject
	}
	mut gb_r7_h3 := new_graph_builder(cfg_5_nonneg)!
	defer {
		gb_r7_h3.destroy()
	}
	gb_r7_h3.add_edge(0, 1, a60)!
	gb_r7_h3.add_edge(1, 2, 128.0)!
	gb_r7_h3.add_edge(2, 3, 128.0)!
	gb_r7_h3.add_edge(3, 4, 128.0)!
	gb_r7_h3.add_edge(0, 4, a60 + 256.0)!
	mut g_r7_h3 := gb_r7_h3.build()!
	defer {
		g_r7_h3.destroy()
	}
	mut p_r7_h3 := g_r7_h3.shortest_path(&bg, g_r7_h3.node(0)!, g_r7_h3.node(4)!,
		strict_bellman_ford_config())!
	defer {
		p_r7_h3.destroy()
	}
	assert p_r7_h3.is_reachable() && p_r7_h3.len() == 2 && p_r7_h3.total_cost()! == a60 + 256.0

	// Rev R7 M1: fractional diamond tie (0.1 + 0.2 vs 0.2 + 0.1) resolves locally with zero
	// extra relaxations and passes max_relaxations = 10 cleanly.
	mut gb_diam := new_graph_builder(cfg_5_neg)!
	defer {
		gb_diam.destroy()
	}
	gb_diam.add_edge(0, 1, 0.1)!
	gb_diam.add_edge(1, 3, 0.2)!
	gb_diam.add_edge(0, 2, 0.2)!
	gb_diam.add_edge(2, 3, 0.1)!
	gb_diam.add_edge(3, 4, -0.05)!
	mut g_diam := gb_diam.build()!
	defer {
		g_diam.destroy()
	}
	bf_10 := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(10)
	}
	mut p_diam := g_diam.shortest_path(&bg, g_diam.node(0)!, g_diam.node(4)!, bf_10)!
	defer {
		p_diam.destroy()
	}
	assert p_diam.is_reachable() && p_diam.relaxed_edges() == 10
		&& math.abs(p_diam.total_cost()! - 0.25) < 1e-15

	// Adv R8 H3: primary overflow before seeing reachable NaN edge must still reject fail-closed.
	cfg_nan_prop := GraphBuilderConfig{
		node_count:       3
		max_edges:        6
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .propagate
	}
	mut gb_nan := new_graph_builder(cfg_nan_prop)!
	defer {
		gb_nan.destroy()
	}
	a1023 := math.ldexp(1.0, 1023)
	gb_nan.add_edge(0, 1, a1023)!
	gb_nan.add_edge(0, 2, 0.0)!
	gb_nan.add_edge(1, 2, a1023)!
	gb_nan.add_edge(2, 0, math.nan())!
	mut g_nan := gb_nan.build()!
	defer {
		g_nan.destroy()
	}
	if mut p := g_nan.shortest_path(&bg, g_nan.node(0)!, g_nan.node(2)!,
		strict_bellman_ford_config()) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Adv R8 M2: Boldo-Melquiond correctly rounded expansion reduction avoids double rounding
	// on unique chain 1 + 2^-53 + 2^-107 -> 0x1.0000000000001p+0.
	mut gb_dr := new_graph_builder(cfg_4)!
	defer {
		gb_dr.destroy()
	}
	gb_dr.add_edge(0, 1, 1.0)!
	gb_dr.add_edge(1, 2, math.ldexp(1.0, -53))!
	gb_dr.add_edge(2, 3, math.ldexp(1.0, -107))!
	mut g_dr := gb_dr.build()!
	defer {
		g_dr.destroy()
	}
	mut p_dr := g_dr.shortest_path(&bg, g_dr.node(0)!, g_dr.node(3)!, strict_bellman_ford_config())!
	defer {
		p_dr.destroy()
	}
	assert p_dr.is_reachable()
		&& math.f64_bits(p_dr.total_cost()!) == u64(0x3ff0000000000001)

	// Adv R8 M3: single large exact edge (0->1: 2^1023) with max_relaxations = 1 routes to local
	// exact certification without charging a second relaxation pass.
	cfg_2_big := GraphBuilderConfig{
		node_count:       2
		max_edges:        2
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_big1 := new_graph_builder(cfg_2_big)!
	defer {
		gb_big1.destroy()
	}
	gb_big1.add_edge(0, 1, a1023)!
	mut g_big1 := gb_big1.build()!
	defer {
		g_big1.destroy()
	}
	bf_1_big := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(1)
	}
	mut p_big1 := g_big1.shortest_path(&bg, g_big1.node(0)!, g_big1.node(1)!, bf_1_big)!
	defer {
		p_big1.destroy()
	}
	assert p_big1.is_reachable() && p_big1.relaxed_edges() == 1 && p_big1.total_cost()! == a1023

	// Adv R9 M1: cross-tier rounding where hi_rem (3.5*2^500) + lo (0.75*2^500) crosses the
	// half-ULP midpoint of 2^555 (4*2^500) -> bit-exact 0x1.0000000000001p+555.
	mut gb_r9_m1 := new_graph_builder(cfg_4)!
	defer {
		gb_r9_m1.destroy()
	}
	gb_r9_m1.add_edge(0, 1, math.ldexp(1.0, 555))!
	gb_r9_m1.add_edge(1, 2, 7.0 * math.ldexp(1.0, 499))!
	gb_r9_m1.add_edge(2, 3, 3.0 * math.ldexp(1.0, 498))!
	mut g_r9_m1 := gb_r9_m1.build()!
	defer {
		g_r9_m1.destroy()
	}
	mut p_r9_m1 := g_r9_m1.shortest_path(&bg, g_r9_m1.node(0)!, g_r9_m1.node(3)!,
		strict_bellman_ford_config())!
	defer {
		p_r9_m1.destroy()
	}
	want_m1 := math.nextafter(math.ldexp(1.0, 555), math.inf(1))
	assert p_r9_m1.is_reachable() && p_r9_m1.total_cost()! == want_m1

	// Adv R6 M2: exact single subnormal negative edge (0->1: -2^-1074) with max_relaxations = 1
	// does NOT trigger spurious fallback (0 rounding error -> exactly 1 relaxation).
	cfg_2 := GraphBuilderConfig{
		node_count:       2
		max_edges:        2
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_sub1 := new_graph_builder(cfg_2)!
	defer {
		gb_sub1.destroy()
	}
	delta_w := -math.f64_from_bits(u64(1))
	gb_sub1.add_edge(0, 1, delta_w)!
	mut g_sub1 := gb_sub1.build()!
	defer {
		g_sub1.destroy()
	}
	bf_1 := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(1)
	}
	mut p_sub1 := g_sub1.shortest_path(&bg, g_sub1.node(0)!, g_sub1.node(1)!, bf_1)!
	defer {
		p_sub1.destroy()
	}
	assert p_sub1.is_reachable() && p_sub1.relaxed_edges() == 1 && p_sub1.total_cost()! == delta_w

	// Adv H3 & H1: 100-node negative-edge DAG with 1e20/-1 absorption requires exact fallback
	// to find the true optimal 100-node path (0->99->...->1), and strictly honors max_relaxations.
	cfg_dag100 := GraphBuilderConfig{
		node_count:       100
		max_edges:        200
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .reject
	}
	mut gb_dag := new_graph_builder(cfg_dag100)!
	defer {
		gb_dag.destroy()
	}
	for i := 1; i < 100; i++ {
		gb_dag.add_edge(0, i, 1e20)!
	}
	for i := 2; i < 100; i++ {
		gb_dag.add_edge(i, i - 1, -1.0)!
	}
	mut g_dag := gb_dag.build()!
	defer {
		g_dag.destroy()
	}
	bf_short := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(394)
	}
	if mut p := g_dag.shortest_path(&bg, g_dag.node(0)!, g_dag.node(1)!, bf_short) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut p_dag_opt := g_dag.shortest_path(&bg, g_dag.node(0)!, g_dag.node(1)!, strict_bellman_ford_config())!
	defer {
		p_dag_opt.destroy()
	}
	assert p_dag_opt.is_reachable() && p_dag_opt.len() == 100

	// Well-conditioned 100-node negative-edge DAG (0->i: 1000.0, i->i-1: -1.0) does 0 extra
	// relaxations beyond the primary pass (passes at exact primary budget, fails at budget - 1).
	mut gb_dag_ok := new_graph_builder(cfg_dag100)!
	defer {
		gb_dag_ok.destroy()
	}
	for i := 1; i < 100; i++ {
		gb_dag_ok.add_edge(0, i, 1000.0)!
	}
	for i := 2; i < 100; i++ {
		gb_dag_ok.add_edge(i, i - 1, -1.0)!
	}
	mut g_dag_ok := gb_dag_ok.build()!
	defer {
		g_dag_ok.destroy()
	}
	mut p_dag_unlim := g_dag_ok.shortest_path(&bg, g_dag_ok.node(0)!, g_dag_ok.node(1)!,
		strict_bellman_ford_config())!
	dag_exact_rel := p_dag_unlim.relaxed_edges()
	assert p_dag_unlim.is_reachable() && p_dag_unlim.total_cost()! == 902.0
		&& p_dag_unlim.len() == 100
	p_dag_unlim.destroy()
	bf_dag_exact := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(dag_exact_rel)
	}
	mut p_dag_ex := g_dag_ok.shortest_path(&bg, g_dag_ok.node(0)!, g_dag_ok.node(1)!,
		bf_dag_exact)!
	defer {
		p_dag_ex.destroy()
	}
	assert p_dag_ex.is_reachable() && p_dag_ex.relaxed_edges() == dag_exact_rel
	bf_dag_minus1 := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(dag_exact_rel - 1)
	}
	if mut p := g_dag_ok.shortest_path(&bg, g_dag_ok.node(0)!, g_dag_ok.node(1)!, bf_dag_minus1) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// Non-DAG SCC with clean positive cycle (0->1: 0, 1->2: 2, 2->1: -1): exact Johnson
	// potential proves optimality and zero negative cycles in 6 relaxations (no extra SCC pass).
	mut gb_scc_clean := new_graph_builder(cfg_cyc)!
	defer {
		gb_scc_clean.destroy()
	}
	gb_scc_clean.add_edge(0, 1, 0.0)!
	gb_scc_clean.add_edge(1, 2, 2.0)!
	gb_scc_clean.add_edge(2, 1, -1.0)!
	mut g_scc_clean := gb_scc_clean.build()!
	defer {
		g_scc_clean.destroy()
	}
	mut p_scc_clean := g_scc_clean.shortest_path(&bg, g_scc_clean.node(0)!, g_scc_clean.node(2)!,
		strict_bellman_ford_config())!
	defer {
		p_scc_clean.destroy()
	}
	assert p_scc_clean.is_reachable() && p_scc_clean.relaxed_edges() == 6
		&& p_scc_clean.total_cost()! == 2.0

	// Overflow-routing non-DAG SCC (0->1: 1e308, 1->2: 1e308, 2->3: -1e308, 3->1: +1.0):
	// triggers primary_overflow -> auxiliary SCC negative-cycle check + exact fallback share
	// the relaxation budget and enforce max_relaxations tightly.
	mut gb_scc_bud := new_graph_builder(cfg_4)!
	defer {
		gb_scc_bud.destroy()
	}
	gb_scc_bud.add_edge(0, 1, 1e308)!
	gb_scc_bud.add_edge(1, 2, 1e308)!
	gb_scc_bud.add_edge(2, 3, -1e308)!
	gb_scc_bud.add_edge(3, 1, 1.0)!
	mut g_scc_bud := gb_scc_bud.build()!
	defer {
		g_scc_bud.destroy()
	}
	mut p_scc_unlim := g_scc_bud.shortest_path(&bg, g_scc_bud.node(0)!, g_scc_bud.node(3)!,
		strict_bellman_ford_config())!
	total_rel := p_scc_unlim.relaxed_edges()
	p_scc_unlim.destroy()
	assert total_rel > 8
	bf_scc_exact := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(total_rel)
	}
	mut p_scc_ok := g_scc_bud.shortest_path(&bg, g_scc_bud.node(0)!, g_scc_bud.node(3)!,
		bf_scc_exact)!
	defer {
		p_scc_ok.destroy()
	}
	assert p_scc_ok.is_reachable() && p_scc_ok.relaxed_edges() == total_rel
		&& p_scc_ok.total_cost()! == 1e308
	bf_scc_short := ShortestPathConfig{
		algorithm:       .bellman_ford
		max_relaxations: resources.finite_limit(total_rel - 1)
	}
	if mut p := g_scc_bud.shortest_path(&bg, g_scc_bud.node(0)!, g_scc_bud.node(3)!, bf_scc_short) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}
