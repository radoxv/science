module main

import base.context as bctx
import base.errors
import base.resources
import drift_v
import graph
import math
import x.json2

fn decode_f64_list_graph(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn bits_fingerprint_int_slice(vals []int) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		parts << '0x${u64(v):016x}'
	}
	return parts.join(',')
}

fn check_single_weight_err(w f64, cfg graph.ShortestPathConfig) !string {
	bcfg := graph.GraphBuilderConfig{
		node_count:       2
		max_edges:        2
		directedness:     .directed
		duplicate_policy: .reject
		self_loop_policy: .reject
		weight_policy:    .allow_negative
		nan_policy:       .propagate
	}
	mut b := graph.new_graph_builder(bcfg)!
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
	mut code := ''
	if mut _ := g.shortest_path(&bg, g.node(0)!, g.node(1)!, cfg) {
	} else {
		code = '${errors.code_of(err)}'
		errors.destroy_error(err)
	}
	return code
}

struct DriftBfsStepClock {
mut:
	ticks u64
}

fn drift_bfs_step_clock_now(ptr voidptr) u64 {
	mut clk := unsafe { &DriftBfsStepClock(ptr) }
	clk.ticks++
	return clk.ticks
}

fn drift_bfs_graph(star bool) !graph.CsrGraph {
	cfg := graph.strict_directed_builder_config(4, 3)!
	mut b := graph.new_graph_builder(cfg)!
	defer {
		b.destroy()
	}
	b.add_edge(0, 1, 1.0)!
	if star {
		b.add_edge(0, 2, 1.0)!
		b.add_edge(0, 3, 1.0)!
	} else {
		b.add_edge(1, 2, 1.0)!
	}
	return b.build()
}

fn run_graph_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut int_out := i64(0)
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	mut observed_writes := []string{}
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'builder_policies_and_edgeless' {
			n := int(ctx.when_int(case_id, 'int_arg')!)
			cfg := graph.strict_directed_builder_config(n, 6)!
			mut b := graph.new_graph_builder(cfg)!
			defer {
				b.destroy()
			}
			mut g0 := b.build()!
			defer {
				g0.destroy()
			}
			edgeless_edges := f64(g0.edge_count())
			edgeless_nodes := f64(g0.node_count())

			mut loop_code := ''
			if _ := b.add_edge(0, 0, 1.0) {
			} else {
				loop_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut neg_code := ''
			if _ := b.add_edge(0, 1, -1.0) {
			} else {
				neg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			b.add_edge(0, 1, 2.0)!
			b.add_edge(0, 1, 3.0)!
			mut dup_code := ''
			if mut _ := b.build() {
			} else {
				dup_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}

			cfg_min := graph.GraphBuilderConfig{
				node_count:       n
				max_edges:        6
				directedness:     .directed
				duplicate_policy: .keep_min_weight
				self_loop_policy: .reject
				weight_policy:    .non_negative_only
				nan_policy:       .reject
			}
			mut b2 := graph.new_graph_builder(cfg_min)!
			defer {
				b2.destroy()
			}
			b2.add_edge(0, 1, 5.0)!
			b2.add_edge(0, 1, 2.0)!
			b2.add_edge(1, 2, 1.0)!
			mut g2 := b2.build()!
			defer {
				g2.destroy()
			}

			items = []f64{cap: 3}
			items << edgeless_edges
			items << edgeless_nodes
			items << f64(g2.edge_count())
			text_out = 'dup=${dup_code}|loop=${loop_code}|neg=${neg_code}'
			unsafe {
				dup_code.free()
				loop_code.free()
				neg_code.free()
			}
		}
		'cross_graph_and_rebuild_node' {
			cfg := graph.strict_directed_builder_config(3, 4)!
			mut b := graph.new_graph_builder(cfg)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			mut g1 := b.build()!
			mut g2 := b.build()!
			defer {
				g1.destroy()
				g2.destroy()
			}
			distinct_gid := g1.id() != g2.id()
			n1 := g1.node(0)!
			mut rebuilt_err := ''
			if _ := g2.out_degree(n1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				rebuilt_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'distinct_gid=${distinct_gid}|rebuilt_err=${rebuilt_err}'
			unsafe { rebuilt_err.free() }
		}
		'dijkstra_valid_and_neg' {
			cfg := graph.strict_directed_builder_config(4, 6)!
			mut b := graph.new_graph_builder(cfg)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			b.add_edge(1, 3, 3.0)!
			b.add_edge(0, 2, 2.0)!
			b.add_edge(2, 3, 5.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			n0 := g.node(0)!
			n3 := g.node(3)!
			mut p := g.shortest_path(&bg, n0, n3, graph.strict_dijkstra_config())!
			defer {
				p.destroy()
			}
			float_out = p.total_cost()!
			mut path_nodes := []int{len: p.len(), init: 0}
			defer {
				unsafe { path_nodes.free() }
			}
			_ = p.copy_nodes_into(mut path_nodes)!
			items = []f64{cap: path_nodes.len}
			for v in path_nodes {
				items << f64(v)
			}

			neg_cfg := graph.GraphBuilderConfig{
				node_count:       2
				max_edges:        2
				directedness:     .directed
				duplicate_policy: .reject
				self_loop_policy: .reject
				weight_policy:    .allow_negative
				nan_policy:       .reject
			}
			mut nb := graph.new_graph_builder(neg_cfg)!
			defer {
				nb.destroy()
			}
			nb.add_edge(0, 1, -1.0)!
			mut ng := nb.build()!
			defer {
				ng.destroy()
			}
			mut neg_err := ''
			if mut _ := ng.shortest_path(&bg, ng.node(0)!, ng.node(1)!, graph.strict_dijkstra_config()) {
			} else {
				neg_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'neg_err=${neg_err}'
			unsafe { neg_err.free() }
		}
		'bellman_ford_neg_reachability' {
			cfg := graph.GraphBuilderConfig{
				node_count:       5
				max_edges:        8
				directedness:     .directed
				duplicate_policy: .reject
				self_loop_policy: .reject
				weight_policy:    .allow_negative
				nan_policy:       .reject
			}
			mut b := graph.new_graph_builder(cfg)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 2.0)!
			b.add_edge(1, 2, -1.0)!
			b.add_edge(3, 4, -2.0)!
			b.add_edge(4, 3, -2.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut p := g.shortest_path(&bg, g.node(0)!, g.node(2)!, graph.strict_bellman_ford_config())!
			defer {
				p.destroy()
			}
			disconn_ok := p.is_reachable()
			float_out = p.total_cost()!
			mut reach_cyc := ''
			if mut _ := g.shortest_path(&bg, g.node(3)!, g.node(2)!, graph.strict_bellman_ford_config()) {
			} else {
				reach_cyc = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'disconn_ok=${disconn_ok}|reach_cyc=${reach_cyc}'
			unsafe { reach_cyc.free() }
		}
		'dag_topo_and_dp' {
			cfg := graph.strict_directed_builder_config(4, 6)!
			mut b := graph.new_graph_builder(cfg)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			b.add_edge(1, 2, 1.0)!
			b.add_edge(2, 3, 1.0)!
			b.add_edge(0, 3, 10.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut topo := g.topological_sort(&bg)!
			defer {
				topo.destroy()
			}
			mut order := []int{len: topo.len(), init: 0}
			defer {
				unsafe { order.free() }
			}
			_ = topo.copy_order_into(mut order)!
			items = []f64{cap: order.len}
			for v in order {
				items << f64(v)
			}
			mut p := g.shortest_path(&bg, g.node(0)!, g.node(3)!, graph.strict_dag_dp_config())!
			defer {
				p.destroy()
			}
			float_out = p.total_cost()!

			mut cb := graph.new_graph_builder(graph.strict_directed_builder_config(2, 2)!)!
			defer {
				cb.destroy()
			}
			cb.add_edge(0, 1, 1.0)!
			cb.add_edge(1, 0, 1.0)!
			mut cg := cb.build()!
			defer {
				cg.destroy()
			}
			mut cyc_err := ''
			if mut _ := cg.topological_sort(&bg) {
			} else {
				cyc_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'cyc_err=${cyc_err}'
			unsafe { cyc_err.free() }
		}
		'components_all' {
			mut ub := graph.new_graph_builder(graph.strict_undirected_builder_config(4,
				4)!)!
			defer {
				ub.destroy()
			}
			ub.add_edge(0, 1, 1.0)!
			ub.add_edge(2, 3, 1.0)!
			mut ug := ub.build()!
			defer {
				ug.destroy()
			}

			mut db := graph.new_graph_builder(graph.strict_directed_builder_config(4,
				6)!)!
			defer {
				db.destroy()
			}
			db.add_edge(0, 1, 1.0)!
			db.add_edge(1, 0, 1.0)!
			db.add_edge(1, 2, 1.0)!
			db.add_edge(2, 3, 1.0)!
			mut dg := db.build()!
			defer {
				dg.destroy()
			}

			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut c_conn := ug.components(&bg, .connected)!
			mut c_weak := dg.components(&bg, .weakly_connected)!
			mut c_scc := dg.components(&bg, .strongly_connected)!
			defer {
				c_conn.destroy()
				c_weak.destroy()
				c_scc.destroy()
			}
			items = []f64{cap: 3}
			items << f64(c_conn.component_count())
			items << f64(c_weak.component_count())
			items << f64(c_scc.component_count())
		}
		'bipartite_matching' {
			mut ub := graph.new_graph_builder(graph.strict_undirected_builder_config(6,
				12)!)!
			defer {
				ub.destroy()
			}
			for u in 0 .. 3 {
				for v in 3 .. 6 {
					ub.add_edge(u, v, 1.0)!
				}
			}
			mut ug := ub.build()!
			defer {
				ug.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut m := ug.bipartite_matching(&bg)!
			defer {
				m.destroy()
			}
			int_out = i64(m.size())

			mut ob := graph.new_graph_builder(graph.strict_undirected_builder_config(3,
				3)!)!
			defer {
				ob.destroy()
			}
			ob.add_edge(0, 1, 1.0)!
			ob.add_edge(1, 2, 1.0)!
			ob.add_edge(2, 0, 1.0)!
			mut og := ob.build()!
			defer {
				og.destroy()
			}
			mut odd_code := ''
			if mut _ := og.bipartite_matching(&bg) {
			} else {
				odd_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}

			mut db := graph.new_graph_builder(graph.strict_directed_builder_config(2,
				2)!)!
			defer {
				db.destroy()
			}
			db.add_edge(0, 1, 1.0)!
			mut dg := db.build()!
			defer {
				dg.destroy()
			}
			mut dir_code := ''
			if mut _ := dg.bipartite_matching(&bg) {
			} else {
				dir_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'odd_cycle=${odd_code}|directed=${dir_code}'
			unsafe {
				odd_code.free()
				dir_code.free()
			}
		}
		'frontier_outcome_and_bfs_overflow' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			samples := decode_f64_list_graph(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut f := graph.new_frontier(4, lim)!
			defer {
				f.destroy()
			}
			o1 := f.try_push(0)!
			_ = f.try_push(1)!
			o2 := f.try_push(0)!
			o3 := f.try_push(2)!
			mut push_code := ''
			if _ := f.push(2) {
			} else {
				push_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut oob_code := ''
			if _ := f.try_push(4) {
			} else {
				oob_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}

			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(4, 4)!)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			b.add_edge(0, 2, 1.0)!
			b.add_edge(0, 3, 1.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut dst := []int{cap: samples.len}
			defer {
				unsafe { dst.free() }
			}
			for v in samples {
				dst << int(math.round(v))
			}
			frame_before = bits_fingerprint_int_slice(dst)
			mut bfs_code := ''
			if _ := g.bfs_distances_into(&bg, g.node(0)!, mut f, mut dst) {
			} else {
				bfs_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_int_slice(dst)
			items = []f64{cap: dst.len}
			for v in dst {
				items << f64(v)
			}
			text_out = 'enq=${o1}|dup=${o2}|full=${o3}|push_err=${push_code}|bfs_err=${bfs_code}|oob=${oob_code}'
			unsafe {
				push_code.free()
				bfs_code.free()
				oob_code.free()
			}
		}
		'topology_snapshot' {
			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(4, 4)!)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			b.add_edge(2, 3, 1.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			topo := g.analyze_topology(&bg)!
			items = []f64{cap: 3}
			items << f64(topo.node_count())
			items << f64(topo.edge_count())
			items << f64(topo.component_count())
			text_out = 'gid_eq=${topo.graph_id() == g.id()}|ver_eq=${topo.version() == g.version()}|dag=${topo.is_dag()}'
		}
		'graph_canceled_and_deadline' {
			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(2, 2)!)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut cctx, mut ch := bctx.with_cancel_bounded(mut bg, 2, 2)!
			defer {
				ch.close()
				cctx.destroy()
			}
			ch.cancel()
			mut cancel_code := ''
			if mut _ := g.shortest_path(&cctx, g.node(0)!, g.node(1)!, graph.strict_dijkstra_config()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				cancel_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut dctx, mut dh := bctx.with_deadline_bounded(mut bg, 1, 2, 2)!
			defer {
				dh.close()
				dctx.destroy()
			}
			mut dl_code := ''
			if mut _ := g.shortest_path(&dctx, g.node(0)!, g.node(1)!, graph.strict_dijkstra_config()) {
			} else {
				dl_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'cancel=${cancel_code}|deadline=${dl_code}'
			unsafe {
				cancel_code.free()
				dl_code.free()
			}
		}
		'graph_zero_and_unset' {
			mut bcfg_code := ''
			if _ := (graph.GraphBuilderConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				bcfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut pcfg_code := ''
			if _ := (graph.ShortestPathConfig{}).validate() {
			} else {
				pcfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			zg := graph.CsrGraph{}
			mut uninit_code := ''
			if _ := zg.node(0) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}

			mut ub := graph.new_graph_builder(graph.strict_undirected_builder_config(3,
				2)!)!
			defer {
				ub.destroy()
			}
			ub.add_edge(0, 1, 1.0)!
			mut ug := ub.build()!
			defer {
				ug.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut upath := ug.shortest_path(&bg, ug.node(0)!, ug.node(2)!, graph.strict_bfs_config())!
			defer {
				upath.destroy()
			}
			mut unreach_code := ''
			if _ := upath.total_cost() {
			} else {
				unreach_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut dir_code := ''
			if mut _ := ug.topological_sort(&bg) {
			} else {
				dir_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bcfg=${bcfg_code}|pcfg=${pcfg_code}|uninit=${uninit_code}|unreach=${unreach_code}|dir=${dir_code}'
			unsafe {
				bcfg_code.free()
				pcfg_code.free()
				uninit_code.free()
				unreach_code.free()
				dir_code.free()
			}
		}
		'zero_one_bfs_valid_and_unreach' {
			cfg_par := graph.GraphBuilderConfig{
				node_count:       7
				max_edges:        20
				directedness:     .directed
				duplicate_policy: .allow_parallel
				self_loop_policy: .allow
				weight_policy:    .non_negative_only
				nan_policy:       .reject
			}
			mut b := graph.new_graph_builder(cfg_par)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 2, 1.0)!
			b.add_edge(0, 3, 1.0)!
			b.add_edge(0, 4, 1.0)!
			b.add_edge(0, 1, 0.0)!
			b.add_edge(1, 2, 0.0)!
			b.add_edge(2, 3, 0.0)!
			b.add_edge(3, 4, 0.0)!
			b.add_edge(4, 1, 0.0)!
			b.add_edge(2, 3, 1.0)!
			b.add_edge(4, 5, 1.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut p01 := g.shortest_path(&bg, g.node(0)!, g.node(5)!, graph.strict_zero_one_bfs_config())!
			mut pd := g.shortest_path(&bg, g.node(0)!, g.node(5)!, graph.strict_dijkstra_config())!
			defer {
				p01.destroy()
				pd.destroy()
			}
			float_out = p01.total_cost()!
			bool_out = float_out == pd.total_cost()!
			mut path_nodes := []int{len: p01.len(), init: 0}
			defer {
				unsafe { path_nodes.free() }
			}
			_ = p01.copy_nodes_into(mut path_nodes)!
			items = []f64{cap: path_nodes.len}
			for v in path_nodes {
				items << f64(v)
			}
			mut pu := g.shortest_path(&bg, g.node(0)!, g.node(6)!, graph.strict_zero_one_bfs_config())!
			defer {
				pu.destroy()
			}
			mut unreach_code := ''
			if _ := pu.total_cost() {
			} else {
				unreach_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'unreach=${unreach_code}'
			unsafe { unreach_code.free() }
		}
		'zero_one_bfs_reject_invalid' {
			cfg01 := graph.strict_zero_one_bfs_config()
			neg_code := check_single_weight_err(-1.0, cfg01)!
			// Primary rejection observed directly from shortest_path on fractional weight 0.5
			mut frac_code := ''
			mut fb := graph.new_graph_builder(graph.strict_directed_builder_config(2,
				2)!)!
			defer {
				fb.destroy()
			}
			fb.add_edge(0, 1, 0.5)!
			mut fg := fb.build()!
			defer {
				fg.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			if mut _ := fg.shortest_path(&bg, fg.node(0)!, fg.node(1)!, cfg01) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				frac_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			gt1_code := check_single_weight_err(2.0, cfg01)!
			nan_code := check_single_weight_err(math.nan(), cfg01)!
			mut mw_code := ''
			bad_cfg := graph.ShortestPathConfig{
				algorithm:       .zero_one_bfs
				max_relaxations: resources.unlimited_limit()
				max_weight:      1
			}
			if _ := bad_cfg.validate() {
			} else {
				mw_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'neg=${neg_code}|frac=${frac_code}|gt1=${gt1_code}|nan=${nan_code}|mw=${mw_code}'
			unsafe {
				neg_code.free()
				frac_code.free()
				gt1_code.free()
				nan_code.free()
				mw_code.free()
			}
		}
		'dial_valid_wrap_and_w0' {
			max_w := int(ctx.when_int(case_id, 'int_arg')!)
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut b0 := graph.new_graph_builder(graph.strict_directed_builder_config(3,
				4)!)!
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
			mut p0 := g0.shortest_path(&bg, g0.node(0)!, g0.node(2)!, graph.strict_dial_config(0)!)!
			defer {
				p0.destroy()
			}
			c0 := p0.total_cost()!

			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(6, 10)!)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 3.0)!
			b.add_edge(0, 2, 3.0)!
			b.add_edge(0, 3, 1.0)!
			b.add_edge(3, 1, 0.0)!
			b.add_edge(1, 4, 3.0)!
			b.add_edge(4, 5, 3.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut pd := g.shortest_path(&bg, g.node(0)!, g.node(5)!, graph.strict_dial_config(max_w)!)!
			mut pk := g.shortest_path(&bg, g.node(0)!, g.node(5)!, graph.strict_dijkstra_config())!
			defer {
				pd.destroy()
				pk.destroy()
			}
			float_out = pd.total_cost()!
			bool_out = float_out == pk.total_cost()! && c0 == 0.0
			mut path_nodes := []int{len: pd.len(), init: 0}
			defer {
				unsafe { path_nodes.free() }
			}
			_ = pd.copy_nodes_into(mut path_nodes)!
			items = []f64{cap: path_nodes.len}
			for v in path_nodes {
				items << f64(v)
			}
			text_out = 'w0_cost=${int(c0)}'
		}
		'dial_reject_invalid' {
			mut unset_code := ''
			unset_cfg := graph.ShortestPathConfig{
				algorithm:       .dial_buckets
				max_relaxations: resources.unlimited_limit()
			}
			if _ := unset_cfg.validate() {
			} else {
				unset_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut neg_mw_code := ''
			if _ := graph.strict_dial_config(-1) {
			} else {
				neg_mw_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cap_code := ''
			if _ := graph.strict_dial_config(graph.max_dial_bucket_weight + 1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				cap_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			cfg4 := graph.strict_dial_config(4)!
			gt_mw_code := check_single_weight_err(5.0, cfg4)!
			frac_code := check_single_weight_err(1.5, cfg4)!
			neg_w_code := check_single_weight_err(-1.0, cfg4)!
			nan_code := check_single_weight_err(math.nan(), cfg4)!

			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(3, 4)!)!
			defer {
				b.destroy()
			}
			b.add_edge(0, 1, 1.0)!
			b.add_edge(1, 2, 1.0)!
			mut g := b.build()!
			defer {
				g.destroy()
			}
			mut bg := bctx.background()
			defer {
				bg.destroy()
			}
			mut relax_code := ''
			lim_cfg := graph.ShortestPathConfig{
				algorithm:       .dial_buckets
				max_relaxations: resources.finite_limit(1)
				max_weight:      4
			}
			if mut _ := g.shortest_path(&bg, g.node(0)!, g.node(2)!, lim_cfg) {
			} else {
				relax_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'unset=${unset_code}|neg_mw=${neg_mw_code}|cap=${cap_code}|gt_mw=${gt_mw_code}|frac=${frac_code}|neg_w=${neg_w_code}|nan=${nan_code}|relax=${relax_code}'
			unsafe {
				unset_code.free()
				neg_mw_code.free()
				cap_code.free()
				gt_mw_code.free()
				frac_code.free()
				neg_w_code.free()
				nan_code.free()
				relax_code.free()
			}
		}
		'bfs_do_parity' {
			alpha := int(ctx.when_int(case_id, 'int_arg')!)
			beta := int(ctx.when_int(case_id, 'int_limit')!)
			n := 23
			mut bu := graph.new_graph_builder(graph.strict_undirected_builder_config(n,
				400)!)!
			mut bd := graph.new_graph_builder(graph.strict_directed_builder_config(n, 400)!)!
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
			mut bg := bctx.background()
			mut rev := gd.build_reverse_index(&bg)!
			mut fr := graph.new_frontier(n, n)!
			mut d_td := []int{len: n, init: -1}
			mut d_do := []int{len: n, init: -1}
			mut d_rev := []int{len: n, init: -1}
			defer {
				gu.destroy()
				gd.destroy()
				rev.destroy()
				fr.destroy()
				bg.destroy()
				unsafe {
					d_td.free()
					d_do.free()
					d_rev.free()
				}
			}
			frame_before = bits_fingerprint_int_slice(d_do)
			dcfg := graph.BfsDirectionConfig{
				alpha:           alpha
				beta:            beta
				max_relaxations: resources.unlimited_limit()
			}
			_ = gu.bfs_distances_into(&bg, gu.node(0)!, mut fr, mut d_td)!
			rep_u := gu.bfs_distances_direction_optimizing_into(&bg, gu.node(0)!, mut d_do,
				dcfg)!
			rep_d := gd.bfs_distances_direction_optimizing_with_reverse_into(&bg, gd.node(0)!,
				&rev, mut d_rev, dcfg)!
			frame_after = bits_fingerprint_int_slice(d_do)
			mut td_edges := u64(0)
			mut eq := rep_u.reached_count == rep_d.reached_count
			for i := 0; i < n; i++ {
				if d_do[i] != d_td[i] || d_rev[i] != d_td[i] {
					eq = false
				}
				if d_td[i] != -1 {
					td_edges += u64(gd.out_degree(gd.node(i)!)!)
				}
			}
			sp_cfg := graph.strict_bfs_direction_optimizing_config_with(alpha, beta, resources.unlimited_limit())!
			mut p_do := gd.shortest_path_with_reverse(&bg, gd.node(0)!, gd.node(15)!,
				&rev, sp_cfg)!
			mut p_td := gd.shortest_path(&bg, gd.node(0)!, gd.node(15)!, graph.strict_bfs_config())!
			defer {
				p_do.destroy()
				p_td.destroy()
			}
			pred := (p_do.node_at(1)!).index()
			bool_out = eq && p_do.total_cost()! == p_td.total_cost()!
			int_out = rep_u.reached_count
			items = []f64{cap: 5}
			items << f64(d_do[0])
			items << f64(d_do[1])
			items << f64(d_do[15])
			items << f64(d_do[21])
			items << f64(d_do[22])
			bu_u := rep_u.bottom_up_levels > 0
			bu_d := rep_d.bottom_up_levels > 0
			fewer := rep_d.inspected_edges < td_edges
			text_out = 'bu_u=${bu_u}|bu_d=${bu_d}|fewer=${fewer}|pred=${pred}'
			observed_writes = ['dst']
		}
		'bfs_do_budget_atomic' {
			lim := u64(ctx.when_int(case_id, 'int_limit')!)
			samples := decode_f64_list_graph(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			n := samples.len
			mut b := graph.new_graph_builder(graph.strict_undirected_builder_config(n, 20)!)!
			defer {
				b.destroy()
			}
			for i := 0; i < n; i++ {
				for j := i + 1; j < n; j++ {
					b.add_edge(i, j, 1.0)!
				}
			}
			mut g := b.build()!
			mut bg := bctx.background()
			mut dst := []int{cap: n}
			defer {
				g.destroy()
				bg.destroy()
				unsafe { dst.free() }
			}
			for v in samples {
				dst << int(math.round(v))
			}
			frame_before = bits_fingerprint_int_slice(dst)
			dcfg := graph.BfsDirectionConfig{
				alpha:           2
				beta:            4
				max_relaxations: resources.finite_limit(lim)
			}
			mut dist_code := ''
			if _ := g.bfs_distances_direction_optimizing_into(&bg, g.node(0)!, mut dst,
				dcfg)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				dist_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_int_slice(dst)
			sp_cfg := graph.strict_bfs_direction_optimizing_config_with(2, 4, resources.finite_limit(1))!
			mut sp_code := ''
			if mut _ := g.shortest_path(&bg, g.node(0)!, g.node(n - 1)!, sp_cfg) {
			} else {
				sp_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			items = []f64{cap: dst.len}
			for v in dst {
				items << f64(v)
			}
			text_out = 'dist=${dist_code}|sp=${sp_code}'
			unsafe {
				dist_code.free()
				sp_code.free()
			}
		}
		'bfs_do_fail_closed' {
			samples := decode_f64_list_graph(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut dcfg_code := ''
			if _ := (graph.BfsDirectionConfig{}).validate() {
			} else {
				dcfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut sp_miss := ''
			miss_cfg := graph.ShortestPathConfig{
				algorithm:       .bfs_direction_optimizing
				max_relaxations: resources.unlimited_limit()
			}
			if _ := miss_cfg.validate() {
			} else {
				sp_miss = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut sp_other := ''
			other_cfg := graph.ShortestPathConfig{
				algorithm:       .bfs_unweighted
				max_relaxations: resources.unlimited_limit()
				bfs_alpha:       14
			}
			if _ := other_cfg.validate() {
			} else {
				sp_other = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bg := bctx.background()
			mut b := graph.new_graph_builder(graph.strict_directed_builder_config(2, 2)!)!
			b.add_edge(0, 1, 1.0)!
			mut g1 := b.build()!
			mut g2 := b.build()!
			mut rev2 := g2.build_reverse_index(&bg)!
			mut dst := []int{cap: samples.len}
			for v in samples {
				dst << int(math.round(v))
			}
			defer {
				b.destroy()
				g1.destroy()
				g2.destroy()
				rev2.destroy()
				bg.destroy()
				unsafe { dst.free() }
			}
			frame_before = bits_fingerprint_int_slice(dst)
			z_rev := graph.ReverseIndex{}
			mut uninit_code := ''
			if _ := g1.bfs_distances_direction_optimizing_with_reverse_into(&bg, g1.node(0)!,
				&z_rev, mut dst, graph.strict_direction_optimizing_bfs_config())
			{
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut xgraph_code := ''
			if _ := g1.bfs_distances_direction_optimizing_with_reverse_into(&bg, g1.node(0)!,
				&rev2, mut dst, graph.strict_direction_optimizing_bfs_config())
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				xgraph_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_int_slice(dst)
			items = []f64{cap: dst.len}
			for v in dst {
				items << f64(v)
			}
			text_out = 'dcfg=${dcfg_code}|sp_miss=${sp_miss}|sp_other=${sp_other}|uninit=${uninit_code}|xgraph=${xgraph_code}'
			unsafe {
				dcfg_code.free()
				sp_miss.free()
				sp_other.free()
				uninit_code.free()
				xgraph_code.free()
			}
		}
		'bfs_scratch_and_in_place_parity' {
			mut g := drift_bfs_graph(false)!
			mut bg := bctx.background()
			mut expected := []int{len: 4}
			mut dst := []int{len: 4}
			mut in_place := []int{len: 4}
			mut scratch := []int{len: 4}
			defer {
				g.destroy()
				bg.destroy()
				unsafe {
					expected.free()
					dst.free()
					in_place.free()
					scratch.free()
				}
			}
			mut fr := graph.new_frontier(4, 4)!
			defer {
				fr.destroy()
			}
			n0 := g.node(0)!
			frame_before = bits_fingerprint_int_slice(dst)
			expected_reached := g.bfs_distances_into(&bg, n0, mut fr, mut expected)!
			reached := g.bfs_distances_into_with_scratch(&bg, n0, mut fr, mut scratch, mut dst)!
			in_place_reached := g.bfs_distances_in_place(&bg, n0, mut fr, mut in_place)!
			int_out = i64(reached)
			bool_out = reached == expected_reached && in_place_reached == expected_reached
				&& dst == expected && in_place == expected
			items = dst.map(f64(it))
			frame_after = bits_fingerprint_int_slice(dst)
			if frame_before != frame_after {
				observed_writes = ['dst']
			}
		}
		'bfs_scratch_overlap_and_atomic', 'bfs_mid_cancel_clears_frontier' {
			samples := decode_f64_list_graph(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut g := drift_bfs_graph(true)!
			mut dst := samples.map(int(it))
			mut scratch := []int{len: dst.len}
			defer {
				g.destroy()
				unsafe {
					dst.free()
					scratch.free()
				}
			}
			n0 := g.node(0)!
			mut fr := graph.new_frontier(4, 4)!
			defer {
				fr.destroy()
			}
			frame_before = bits_fingerprint_int_slice(dst)
			if op == 'bfs_scratch_overlap_and_atomic' {
				lim := int(ctx.when_int(case_id, 'int_limit')!)
				mut bg := bctx.background()
				defer {
					bg.destroy()
				}
				mut same := int(0)
				if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut fr, mut dst, mut dst) {
				} else {
					ok = false
					same = errors.code_of(err)
					err_code = '${same}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
				for i, v in dst {
					assert v == int(samples[i])
				}
				mut shared_buf := []int{len: dst.len + 1}
				defer {
					unsafe { shared_buf.free() }
				}
				for i in 0 .. shared_buf.len {
					shared_buf[i] = -9 - i
				}
				mut lo := unsafe { shared_buf[0..dst.len] }
				mut mid := unsafe { shared_buf[1..] }
				mut lo_mid := int(0)
				if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut fr, mut lo, mut mid) {
				} else {
					lo_mid = errors.code_of(err)
					errors.destroy_error(err)
				}
				for i, v in shared_buf {
					assert v == -9 - i
				}
				mut mid_lo := int(0)
				if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut fr, mut mid, mut lo) {
				} else {
					mid_lo = errors.code_of(err)
					errors.destroy_error(err)
				}
				for i, v in shared_buf {
					assert v == -9 - i
				}
				mut limited := graph.new_frontier(4, lim)!
				defer {
					limited.destroy()
				}
				mut overflow := int(0)
				if _ := g.bfs_distances_into_with_scratch(&bg, n0, mut limited, mut scratch, mut dst) {
				} else {
					overflow = errors.code_of(err)
					errors.destroy_error(err)
				}
				text_out = 'same=${same}|lo_mid=${lo_mid}|mid_lo=${mid_lo}|overflow=${overflow}'
			} else {
				mut clk := DriftBfsStepClock{}
				src := bctx.new_monotonic_source(drift_bfs_step_clock_now, voidptr(&clk), 77)!
				mut root := bctx.background_with_clock(src)!
				defer {
					root.destroy()
				}
				mut deadline, mut cancel_h := bctx.with_deadline_bounded(mut root, 3, 2, 2)!
				defer {
					cancel_h.close()
					deadline.destroy()
				}
				// Tick 3 expires after node 0 has queued its three neighbors.
				clk.ticks = 0
				if _ := g.bfs_distances_into_with_scratch(&deadline, n0, mut fr, mut scratch, mut dst) {
				} else {
					ok = false
					err_code = '${errors.code_of(err)}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
				bool_out = fr.is_empty()
			}
			items = dst.map(f64(it))
			frame_after = bits_fingerprint_int_slice(dst)
		}
		else {
			return error('unsupported science-graph operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(frame_before)
	dst_frame['after'] = json2.Any(frame_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			dst_frame.free()
			frame_map.free()
			frame_json.free()
		}
	}
	ctx.check_frame(case_id, frame_json)!

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_json)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			items_json.free()
			obs_map.free()
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_science_graph_contract() ! {
	cases := [
		'builder-policies-and-edgeless-graph',
		'node-id-fresh-gid-on-rebuild-and-cross-graph-rejected',
		'dijkstra-shortest-path-and-negative-weight-reject',
		'bellman-ford-disconnected-vs-source-reachable-negative-cycle',
		'dag-topological-sort-and-dag-shortest-path',
		'components-undirected-weak-and-tarjan-scc',
		'bipartite-matching-hopcroft-karp-undirected-and-odd-cycle-reject',
		'bounded-frontier-push-outcome-and-bfs-overflow-atomic',
		'topology-snapshot-graph-id-version-and-connectivity',
		'cooperative-context-cancellation-and-deadline',
		'unset-policy-zero-value-and-unreachable-fail-closed',
		'zero-one-bfs-shortest-path-zero-cycle-and-unreachable',
		'zero-one-bfs-rejects-invalid-weights-fail-closed',
		'dial-buckets-shortest-path-wrap-and-zero-max-weight',
		'dial-buckets-rejects-invalid-config-and-weights-fail-closed',
		'bfs-direction-optimizing-undirected-and-directed-reverse-parity',
		'bfs-direction-optimizing-budget-limit-error-atomic',
		'bfs-direction-optimizing-config-and-cross-graph-reverse-fail-closed',
		'bfs-distances-with-scratch-and-in-place-parity',
		'bfs-distances-with-scratch-rejects-overlap-and-preserves-dst-on-overflow',
		'bfs-distances-mid-traversal-deadline-clears-frontier',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'science-graph'
		test:     'tools.drift.tests.science_graph_drift_test#test_science_graph_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_graph_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
