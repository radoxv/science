module graph

import base.errors

fn test_graph_config_validation_and_zero_values() {
	bcfg := GraphBuilderConfig{}
	if _ := bcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	pcfg := ShortestPathConfig{}
	if _ := pcfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut zero_g := CsrGraph{}
	assert !zero_g.is_valid()
	zero_g.destroy()
	mut zero_f := Frontier{}
	assert !zero_f.is_valid()
	zero_f.destroy()
}
