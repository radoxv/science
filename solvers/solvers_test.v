module solvers

import base.errors

fn test_solvers_config_validation_and_zero_values() {
	tol := Tolerance{}
	if _ := tol.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_tolerance
		errors.destroy_error(err)
	}
	lcfg := LinearSolveConfig{}
	if _ := lcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	icfg := IntegratorConfig{}
	if _ := icfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	ccfg := ConstrainedConfig{}
	if _ := ccfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}
