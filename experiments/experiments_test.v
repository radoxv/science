module experiments

import base.errors

fn test_experiments_config_validation_and_zero_values() {
	ecfg := ExperimentConfig{}
	if _ := ecfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	scfg := SweepConfig{}
	if _ := scfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_spec := ExperimentSpec{}
	assert !zero_spec.is_valid()
	zero_spec.destroy()
	mut zero_res := RunReport{}
	assert !zero_res.is_valid()
	zero_res.destroy()
}
