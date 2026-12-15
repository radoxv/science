module science

fn test_version_and_error_range() {
	assert version == '0.2.0'
	assert error_range_min == 230000
	assert error_range_max == 232999
	assert error_range_min < error_range_max
}
