module sparse

import base.errors

fn test_sparse_config_validation_and_zero_values() {
	bcfg := BuilderConfig{}
	if _ := bcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_shape
		errors.destroy_error(err)
	}
	scfg := SpMvConfig{}
	if _ := scfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	pcfg := PreconditionerConfig{}
	if _ := pcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_csr := Csr{}
	assert !zero_csr.is_valid()
	zero_csr.destroy()
}
