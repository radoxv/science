module interval

fn test_interval_error_code_range() {
	assert err_invalid_policy >= 231500 && err_length_mismatch <= 231999
}
