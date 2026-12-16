module main

import base.errors
import drift_v
import math
import science.sparse
import x.json2

fn decode_f64_list_sparse(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn decode_f64_when_sparse(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	val := ctx.when_any(case_id, key)!
	return match val {
		f64 { val }
		i64 { f64(val) }
		int { f64(val) }
		else { error('when."${key}" is not numeric') }
	}
}

fn bits_fingerprint_slice(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		parts << '0x${math.f64_bits(v):016x}'
	}
	return parts.join(',')
}

fn run_sparse_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	mut observed_writes := []string{}
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'builder_dup_then_drop' {
			tol := decode_f64_when_sparse(ctx, case_id, 'float_tol')!
			samples := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			bcfg := sparse.BuilderConfig{
				rows:             2
				cols:             2
				max_entries:      4
				duplicate_policy: .sum
				zero_drop:        .drop_below_tol
				drop_tol:         tol
				nan_policy:       .reject
			}
			mut b := sparse.new_sparse_builder(bcfg)!
			defer {
				b.destroy()
			}
			b.add(0, 0, samples[0])!
			b.add(0, 0, samples[1])!
			b.add(0, 1, samples[2])!
			b.add(0, 1, samples[3])!

			mut csr := b.build_csr()!
			defer {
				csr.destroy()
			}
			v00 := csr.get(0, 0)!
			v01 := csr.get(0, 1)!

			mut coo := b.build_coo()!
			defer {
				coo.destroy()
			}
			mut rej_code := ''
			if mut _ := coo.to_csr(.reject, .drop_exact_zero, 0.0, .reject) {
			} else {
				rej_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut csr_eq := coo.to_csr(.sum, .drop_below_tol, v01, .reject)!
			defer {
				csr_eq.destroy()
			}
			items = []f64{cap: 4}
			items << v00
			items << f64(csr.nnz())
			items << v01
			items << f64(csr_eq.nnz())
			text_out = 'reject=${rej_code}'
			unsafe { rej_code.free() }
		}
		'format_roundtrip_and_zero_nnz' {
			samples := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			rp0 := [0, 0, 0]
			ci0 := []int{}
			v0 := []f64{}
			defer {
				unsafe {
					rp0.free()
					ci0.free()
					v0.free()
				}
			}
			mut z := sparse.new_csr(2, 2, rp0, ci0, v0, .reject)!
			defer {
				z.destroy()
			}
			mut zt := z.transpose()!
			defer {
				zt.destroy()
			}
			mut zcsc := z.to_csc()!
			defer {
				zcsc.destroy()
			}

			bcfg := sparse.strict_builder_config(2, 2, 4)!
			mut b := sparse.new_sparse_builder(bcfg)!
			defer {
				b.destroy()
			}
			b.add(0, 0, samples[0])!
			b.add(0, 1, samples[1])!
			b.add(1, 0, samples[2])!
			b.add(1, 1, samples[3])!
			mut coo := b.build_coo()!
			mut csr1 := coo.to_csr(.sum, .drop_exact_zero, 0.0, .reject)!
			mut csc := csr1.to_csc()!
			mut csr2 := csc.to_csr()!
			mut at := csr2.transpose()!
			mut att := at.transpose()!
			defer {
				coo.destroy()
				csr1.destroy()
				csc.destroy()
				csr2.destroy()
				at.destroy()
				att.destroy()
			}
			items = []f64{cap: 6}
			items << f64(z.nnz())
			items << f64(csr2.nnz())
			items << at.get(0, 0)!
			items << at.get(0, 1)!
			items << at.get(1, 0)!
			items << at.get(1, 1)!
			bool_out = zt.nnz() == 0 && zcsc.nnz() == 0 && att.get(0, 0)! == samples[0]
				&& att.get(0, 1)! == samples[1] && att.get(1, 0)! == samples[2]
				&& att.get(1, 1)! == samples[3]
		}
		'spmv_alpha_beta' {
			alpha := decode_f64_when_sparse(ctx, case_id, 'float_input')!
			beta := decode_f64_when_sparse(ctx, case_id, 'float_arg')!
			sa := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_sparse(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 2, 4]
			ci := [0, 1, 0, 1]
			x := [sb[0], sb[1]]
			mut dst := [sb[2], sb[3]]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					x.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(2, 2, rp, ci, sa, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			cfg := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        alpha
				beta:         beta
			}
			a.mul_vec_into(x, mut dst, cfg)!
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
			observed_writes = ['dst']
		}
		'spmv_beta_zero_nan_overwrite' {
			sa := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_sparse(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 1]
			ci := [0]
			mut dst1 := [math.nan()]
			mut dst2 := [-math.nan()]
			mut dst3 := [math.inf(1)]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					dst1.free()
					dst2.free()
					dst3.free()
				}
			}
			mut a := sparse.new_csr(1, 1, rp, ci, sa, .reject)!
			mut ac := sparse.new_csc(1, 1, rp, ci, sa, .reject)!
			defer {
				a.destroy()
				ac.destroy()
			}
			frame_before = bits_fingerprint_slice(dst1)
			cfg0 := sparse.strict_spmv_config()
			cfg_neg0 := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         -0.0
			}
			a.mul_vec_into(sb, mut dst1, cfg0)!
			a.mul_vec_into(sb, mut dst2, cfg_neg0)!
			ac.mul_vec_into(sb, mut dst3, cfg0)!
			frame_after = bits_fingerprint_slice(dst1)
			items = []f64{cap: 3}
			items << dst1[0]
			items << dst2[0]
			items << dst3[0]
			observed_writes = ['dst']
		}
		'spmv_transpose' {
			sa := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_sparse(ctx.when_any(case_id, 'samples_b')!)!
			rp := [0, 2, 4, 6]
			ci := [0, 1, 0, 1, 0, 1]
			mut dst := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					rp.free()
					ci.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(3, 2, rp, ci, sa, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			a.mul_trans_vec_into(sb, mut dst, sparse.strict_spmv_config())!
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
			observed_writes = ['dst']
		}
		'spmv_overlap' {
			mut dst := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			rp := [0, 1, 2]
			ci := [0, 1]
			vals := [2.0, 3.0]
			defer {
				unsafe {
					dst.free()
					rp.free()
					ci.free()
					vals.free()
				}
			}
			mut a := sparse.new_csr(2, 2, rp, ci, vals, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			if _ := a.mul_vec_into(dst, mut dst, sparse.strict_spmv_config()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
		}
		'spmv_nan_atomic' {
			beta := decode_f64_when_sparse(ctx, case_id, 'float_arg')!
			mut dst := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			rp := [0, 1, 2]
			ci := [0, 1]
			vals := [1.0, 1.0]
			x := [1.0, math.nan()]
			defer {
				unsafe {
					dst.free()
					rp.free()
					ci.free()
					vals.free()
					x.free()
				}
			}
			mut a := sparse.new_csr(2, 2, rp, ci, vals, .reject)!
			defer {
				a.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			cfg := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         beta
			}
			if _ := a.mul_vec_into(x, mut dst, cfg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
		}
		'preconditioners_valid' {
			omega := decode_f64_when_sparse(ctx, case_id, 'float_input')!
			sa := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			rp := [0, 1]
			ci := [0]
			vals := [sa[0]]
			r := [sa[1]]
			mut dst := [0.0]
			defer {
				unsafe {
					sa.free()
					rp.free()
					ci.free()
					vals.free()
					r.free()
					dst.free()
				}
			}
			mut a := sparse.new_csr(1, 1, rp, ci, vals, .reject)!
			mut p_jac := sparse.new_preconditioner(&a, sparse.strict_jacobi_config(1e-12)!)!
			mut p_ssor := sparse.new_preconditioner(&a, sparse.strict_ssor_config(omega,
				1e-12)!)!
			mut p_ilu := sparse.new_preconditioner(&a, sparse.strict_ilu0_config(1e-12)!)!
			defer {
				a.destroy()
				p_jac.destroy()
				p_ssor.destroy()
				p_ilu.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			p_jac.apply_into(r, mut dst, .forbid_overlap)!
			d_jac := dst[0]
			p_ssor.apply_into(r, mut dst, .forbid_overlap)!
			d_ssor := dst[0]
			p_ilu.apply_into(r, mut dst, .forbid_overlap)!
			d_ilu := dst[0]
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 3}
			items << d_jac
			items << d_ssor
			items << d_ilu
			observed_writes = ['dst']
		}
		'preconditioner_singular' {
			tol := decode_f64_when_sparse(ctx, case_id, 'float_tol')!
			rp_m := [0, 0]
			ci_m := []int{}
			v_m := []f64{}
			rp_z := [0, 1]
			ci_z := [0]
			v_z := [0.0]
			v_eq := [tol]
			defer {
				unsafe {
					rp_m.free()
					ci_m.free()
					v_m.free()
					rp_z.free()
					ci_z.free()
					v_z.free()
					v_eq.free()
				}
			}
			mut am := sparse.new_csr(1, 1, rp_m, ci_m, v_m, .reject)!
			mut az := sparse.new_csr(1, 1, rp_z, ci_z, v_z, .reject)!
			mut aeq := sparse.new_csr(1, 1, rp_z, ci_z, v_eq, .reject)!
			defer {
				am.destroy()
				az.destroy()
				aeq.destroy()
			}
			mut missing_code := ''
			if mut _ := sparse.new_preconditioner(&am, sparse.strict_jacobi_config(tol)!) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				missing_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut zero_code := ''
			if mut _ := sparse.new_preconditioner(&az, sparse.strict_jacobi_config(0.0)!) {
			} else {
				zero_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut eq_code := ''
			if mut _ := sparse.new_preconditioner(&aeq, sparse.strict_ilu0_config(tol)!) {
			} else {
				eq_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'missing=${missing_code}|zero_tol0=${zero_code}|eq_tol=${eq_code}'
			unsafe {
				missing_code.free()
				zero_code.free()
				eq_code.free()
			}
		}
		'csr_invalid_structure' {
			rp_nm := [0, 2, 1]
			ci_nm := [0]
			v_nm := [1.0]
			rp_u := [0, 2, 2]
			ci_u := [1, 0]
			v_u := [1.0, 2.0]
			rp_oob := [0, 1, 1]
			ci_oob := [2]
			defer {
				unsafe {
					rp_nm.free()
					ci_nm.free()
					v_nm.free()
					rp_u.free()
					ci_u.free()
					v_u.free()
					rp_oob.free()
					ci_oob.free()
				}
			}
			mut nm_code := ''
			if mut _ := sparse.new_csr(2, 2, rp_nm, ci_nm, v_nm, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				nm_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut unsort_code := ''
			if mut _ := sparse.new_csr(2, 2, rp_u, ci_u, v_u, .reject) {
			} else {
				unsort_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut oob_code := ''
			if mut _ := sparse.new_csr(2, 2, rp_oob, ci_oob, v_nm, .reject) {
			} else {
				oob_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'non_mono=${nm_code}|unsorted=${unsort_code}|oob=${oob_code}'
			unsafe {
				nm_code.free()
				unsort_code.free()
				oob_code.free()
			}
		}
		'sparse_zero_and_limits' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut bcfg_zero := ''
			if _ := (sparse.BuilderConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				bcfg_zero = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bcfg_unset := ''
			bad_bcfg := sparse.BuilderConfig{
				rows:        2
				cols:        2
				max_entries: lim
			}
			if _ := bad_bcfg.validate() {
			} else {
				bcfg_unset = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut scfg_code := ''
			if _ := (sparse.SpMvConfig{}).validate() {
			} else {
				scfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut pcfg_code := ''
			if _ := (sparse.PreconditionerConfig{}).validate() {
			} else {
				pcfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			z_csr := sparse.Csr{}
			if _ := z_csr.get(0, 0) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut limit_code := ''
			mut b := sparse.new_sparse_builder(sparse.strict_builder_config(2, 2, lim)!)!
			defer {
				b.destroy()
			}
			b.add(0, 0, 1.0)!
			b.add(0, 1, 2.0)!
			if _ := b.add(1, 0, 3.0) {
			} else {
				limit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bcfg_zero=${bcfg_zero}|bcfg_unset=${bcfg_unset}|scfg=${scfg_code}|pcfg=${pcfg_code}|uninit=${uninit_code}|limit=${limit_code}'
			unsafe {
				bcfg_zero.free()
				bcfg_unset.free()
				scfg_code.free()
				pcfg_code.free()
				uninit_code.free()
				limit_code.free()
			}
		}
		'sell_spmv_transpose_parity' {
			c_h := int(ctx.when_int(case_id, 'int_arg')!)
			sig := int(ctx.when_int(case_id, 'int_limit')!)
			alpha := decode_f64_when_sparse(ctx, case_id, 'float_input')!
			beta := decode_f64_when_sparse(ctx, case_id, 'float_arg')!
			// 5x3 matrix with varying row lengths (3, 1, 0, 2, 1)
			rp := [0, 3, 4, 4, 6, 7]
			ci := [0, 1, 2, 1, 0, 2, 1]
			va := [1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0]
			x := [1.0, 2.0, 3.0]
			xt := [1.0, 2.0, 3.0, 4.0, 5.0]
			mut dst_csr := [2.0, 4.0, 6.0, 8.0, 10.0]
			mut dst_sell := [2.0, 4.0, 6.0, 8.0, 10.0]
			mut dst_s1 := [math.nan(), math.inf(1), -math.nan(), 0.0, 0.0]
			mut dst_c1 := [0.0, 0.0, 0.0, 0.0, 0.0]
			mut dt_csr := [0.0, 0.0, 0.0]
			mut dt_sell := [0.0, 0.0, 0.0]
			defer {
				unsafe {
					rp.free()
					ci.free()
					va.free()
					x.free()
					xt.free()
					dst_csr.free()
					dst_sell.free()
					dst_s1.free()
					dst_c1.free()
					dt_csr.free()
					dt_sell.free()
				}
			}
			mut a := sparse.new_csr(5, 3, rp, ci, va, .reject)!
			mut sm_p := sparse.new_sell_from_csr(&a, sparse.strict_sell_config(c_h, sig)!)!
			mut sm_1 := sparse.new_sell_from_csr(&a, sparse.strict_sell_config(c_h, 1)!)!
			mut sm_8 := sparse.new_sell_from_csr(&a, sparse.strict_sell_config(8, sig)!)!
			mut dst_s8 := [2.0, 4.0, 6.0, 8.0, 10.0]
			mut rt := sm_p.to_csr()!
			defer {
				a.destroy()
				sm_p.destroy()
				sm_1.destroy()
				sm_8.destroy()
				rt.destroy()
				unsafe { dst_s8.free() }
			}
			frame_before = bits_fingerprint_slice(dst_sell)
			cfg_ab := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        alpha
				beta:         beta
			}
			a.mul_vec_into(x, mut dst_csr, cfg_ab)!
			sm_p.mul_vec_into(x, mut dst_sell, cfg_ab)!
			sm_8.mul_vec_into(x, mut dst_s8, cfg_ab)!
			frame_after = bits_fingerprint_slice(dst_sell)
			cfg_neg0 := sparse.SpMvConfig{
				fp_mode:      .approx
				nan_policy:   .reject
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         -0.0
			}
			a.mul_vec_into(x, mut dst_c1, cfg_neg0)!
			sm_1.mul_vec_into(x, mut dst_s1, cfg_neg0)!
			a.mul_trans_vec_into(xt, mut dt_csr, sparse.strict_spmv_config())!
			sm_p.mul_trans_vec_into(xt, mut dt_sell, sparse.strict_spmv_config())!
			mut parity := rt.nnz() == a.nnz() && sm_p.get(3, 2)! == 11.0 && sm_p.get(2, 0)! == 0.0
			for i := 0; i < 5; i++ {
				if math.f64_bits(dst_sell[i]) != math.f64_bits(dst_csr[i])
					|| math.f64_bits(dst_s8[i]) != math.f64_bits(dst_csr[i])
					|| math.f64_bits(dst_s1[i]) != math.f64_bits(dst_c1[i])
				{
					parity = false
				}
			}
			for j := 0; j < 3; j++ {
				if math.f64_bits(dt_sell[j]) != math.f64_bits(dt_csr[j]) {
					parity = false
				}
			}
			bool_out = parity
			items = []f64{cap: 5}
			for v in dst_sell {
				items << v
			}
			observed_writes = ['dst']
		}
		'sell_padding_propagate' {
			c_h := int(ctx.when_int(case_id, 'int_arg')!)
			sig := int(ctx.when_int(case_id, 'int_limit')!)
			rp := [0, 3, 4, 4, 6]
			ci := [0, 1, 2, 1, 0, 2]
			va := [1.0, 2.0, 3.0, 5.0, 7.0, 11.0]
			x := [math.nan(), 2.0, math.inf(1)]
			mut ds_strict := [0.0, 0.0, 0.0, 0.0]
			mut ds_approx := [0.0, 0.0, 0.0, 0.0]
			mut dc_strict := [0.0, 0.0, 0.0, 0.0]
			mut dc_approx := [0.0, 0.0, 0.0, 0.0]
			defer {
				unsafe {
					rp.free()
					ci.free()
					va.free()
					x.free()
					ds_strict.free()
					ds_approx.free()
					dc_strict.free()
					dc_approx.free()
				}
			}
			mut a := sparse.new_csr(4, 3, rp, ci, va, .reject)!
			mut sm := sparse.new_sell_from_csr(&a, sparse.strict_sell_config(c_h, sig)!)!
			defer {
				a.destroy()
				sm.destroy()
			}
			frame_before = bits_fingerprint_slice(ds_strict)
			cfg_ps := sparse.SpMvConfig{
				fp_mode:      .strict
				nan_policy:   .propagate
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         0.0
			}
			cfg_pa := sparse.SpMvConfig{
				fp_mode:      .approx
				nan_policy:   .propagate
				alias_policy: .forbid_overlap
				alpha:        1.0
				beta:         0.0
			}
			a.mul_vec_into(x, mut dc_strict, cfg_ps)!
			a.mul_vec_into(x, mut dc_approx, cfg_pa)!
			sm.mul_vec_into(x, mut ds_strict, cfg_ps)!
			sm.mul_vec_into(x, mut ds_approx, cfg_pa)!
			frame_after = bits_fingerprint_slice(ds_strict)
			bool_out = math.is_nan(ds_strict[0]) && math.is_nan(dc_strict[0])
				&& math.is_nan(ds_strict[3]) && math.is_nan(dc_strict[3])
				&& math.is_nan(ds_approx[0]) && math.is_nan(dc_approx[0])
				&& math.is_nan(ds_approx[3]) && math.is_nan(dc_approx[3])
				&& math.f64_bits(ds_strict[1]) == math.f64_bits(dc_strict[1])
				&& math.f64_bits(ds_strict[2]) == math.f64_bits(dc_strict[2])
				&& math.f64_bits(ds_approx[1]) == math.f64_bits(dc_approx[1])
				&& math.f64_bits(ds_approx[2]) == math.f64_bits(dc_approx[2])
			items = []f64{cap: 4}
			items << ds_strict[1]
			items << ds_strict[2]
			items << ds_approx[1]
			items << ds_approx[2]
			observed_writes = ['dst']
		}
		'sell_fail_closed' {
			mut dst := decode_f64_list_sparse(ctx.when_any(case_id, 'samples')!)!
			rp := [0, 1, 2]
			ci := [0, 1]
			va := [2.0, 3.0]
			x_nan := [1.0, math.nan()]
			defer {
				unsafe {
					dst.free()
					rp.free()
					ci.free()
					va.free()
					x_nan.free()
				}
			}
			mut cfg_code := ''
			if _ := (sparse.SellConfig{}).validate() {
			} else {
				cfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cap_code := ''
			if _ := sparse.strict_sell_config(sparse.max_sell_slice_height + 1, 1) {
			} else {
				cap_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			z_sm := sparse.SellMatrix{}
			if _ := z_sm.get(0, 0) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut a := sparse.new_csr(2, 2, rp, ci, va, .reject)!
			mut sm := sparse.new_sell_from_csr(&a, sparse.strict_sell_config(4, 1)!)!
			defer {
				a.destroy()
				sm.destroy()
			}
			frame_before = bits_fingerprint_slice(dst)
			mut ovlp_code := ''
			if _ := sm.mul_vec_into(dst, mut dst, sparse.strict_spmv_config()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				ovlp_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut nan_code := ''
			if _ := sm.mul_vec_into(x_nan, mut dst, sparse.strict_spmv_config()) {
			} else {
				nan_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_slice(dst)
			items = []f64{cap: 2}
			items << dst[0]
			items << dst[1]
			text_out = 'cfg=${cfg_code}|cap=${cap_code}|uninit=${uninit_code}|ovlp=${ovlp_code}|nan=${nan_code}'
			unsafe {
				cfg_code.free()
				cap_code.free()
				uninit_code.free()
				ovlp_code.free()
				nan_code.free()
			}
		}
		else {
			return error('unsupported science-sparse operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(frame_before)
	dst_frame['after'] = json2.Any(frame_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			frame_json.free()
			frame_map.free()
			dst_frame.free()
		}
	}
	ctx.check_frame(case_id, frame_json)!

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_json)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
			items_json.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_science_sparse_contract() ! {
	cases := [
		'builder-duplicate-then-zero-drop-interaction',
		'zero-nnz-and-format-roundtrip-transpose',
		'csr-spmv-alpha-beta-matches-dense',
		'csr-spmv-beta-zero-overwrites-stale-nan',
		'csr-spmv-transpose-matches-dense',
		'spmv-overlap-denied-error-atomic',
		'spmv-nonzero-beta-nan-reject-error-atomic',
		'preconditioner-jacobi-ssor-omega-half-and-ilu0',
		'preconditioner-singular-pivot-zero-and-tol-boundary',
		'csr-invalid-structure-rejected',
		'unset-policy-zero-value-and-limit-fail-closed',
		'sell-spmv-and-transpose-bit-exact-across-c-sigma',
		'sell-padding-ignored-under-propagate-nonfinite',
		'sell-config-uninit-overlap-and-nan-atomic-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'science-sparse'
		test:     'tools.drift.tests.science_sparse_drift_test#test_science_sparse_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_sparse_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
