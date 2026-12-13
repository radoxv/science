module main

import base.context as bctx
import base.errors
import science
import science.graph
import science.interval
import science.solvers
import science.sparse

fn run() ! {
	mut sb := sparse.new_sparse_builder(sparse.strict_builder_config(3, 3, 9)!)!
	defer {
		sb.destroy()
	}
	sb.add(0, 0, 4.0)!
	sb.add(0, 1, -1.0)!
	sb.add(1, 0, -1.0)!
	sb.add(1, 1, 4.0)!
	sb.add(1, 2, -1.0)!
	sb.add(2, 1, -1.0)!
	sb.add(2, 2, 4.0)!
	mut a := sb.build_csr()!
	defer {
		a.destroy()
	}
	mut pre := sparse.new_preconditioner(&a, sparse.strict_jacobi_config(1e-12)!)!
	defer {
		pre.destroy()
	}
	rhs := [3.0, 2.0, 3.0]
	defer {
		unsafe { rhs.free() }
	}
	mut x := [0.0, 0.0, 0.0]
	defer {
		unsafe { x.free() }
	}
	ctx := bctx.background()
	solver := solvers.new_linear_solver(solvers.strict_cg_config(64, solvers.Tolerance{
		abs_tol: 1e-12
		rel_tol: 1e-12
	})!)!
	rep := solver.solve_preconditioned_into(&ctx, &a, &pre, rhs, mut x)!
	assert rep.status == .converged

	iv_a := interval.new(1.0, 2.0)!
	iv_b := interval.new(3.0, 4.0)!
	bnd := interval.mul(iv_a, iv_b, interval.strict_outward_policy())!
	assert bnd.is_enclosure_guaranteed()

	mut gb := graph.new_graph_builder(graph.strict_directed_builder_config(3, 4)!)!
	defer {
		gb.destroy()
	}
	gb.add_edge(0, 1, 1.5)!
	gb.add_edge(1, 2, 2.5)!
	mut g := gb.build()!
	defer {
		g.destroy()
	}
	n0 := g.node(0)!
	n2 := g.node(2)!
	mut path := g.shortest_path(&ctx, n0, n2, graph.strict_dijkstra_config())!
	defer {
		path.destroy()
	}
	cost := path.total_cost()!
	assert cost == 4.0
	assert science.version == '0.1.1'
	println('science basic example: ok')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('basic example failed')
		exit(1)
	}
}
