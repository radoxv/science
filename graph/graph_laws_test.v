module graph

fn test_graph_error_code_range() {
	assert err_invalid_policy >= 232000 && err_undirected_required <= 232499
}
