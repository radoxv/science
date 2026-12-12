module experiments

fn test_experiments_error_code_range() {
	assert err_invalid_policy >= 232500 && err_allocation_failed <= 232999
}
