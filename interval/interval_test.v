module interval

import base.errors

fn test_interval_policy_and_zero_values() {
	pol := IntervalPolicy{}
	if _ := pol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	zero_iv := Interval{}
	assert !zero_iv.is_valid()
	if _ := zero_iv.lo() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	e := empty()
	assert e.is_valid() && e.is_empty()
}
