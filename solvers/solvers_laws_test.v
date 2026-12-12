module solvers

fn test_solvers_error_code_range() {
	assert err_invalid_policy >= 231000 && err_singular_system <= 231499
}
