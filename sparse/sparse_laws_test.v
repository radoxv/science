module sparse

fn test_sparse_error_code_range() {
	assert err_invalid_policy >= 230500 && err_unsupported_device <= 230999
}
