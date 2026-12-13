module main

import base.errors
import drift_v
import math
import science.interval
import x.json2

fn decode_f64_list_iv(any_val json2.Any) ![]f64 {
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

fn decode_f64_when_iv(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	val := ctx.when_any(case_id, key)!
	return match val {
		f64 { val }
		i64 { f64(val) }
		int { f64(val) }
		else { error('when."${key}" is not numeric') }
	}
}

fn run_interval_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut text_out := ''
	mut items := []f64{}
	observed_writes := []string{}
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
		}
	}

	pol := interval.strict_outward_policy()
	ext := interval.extended_outward_policy()

	match op {
		'add_sub_outward_bits' {
			a := decode_f64_when_iv(ctx, case_id, 'float_input')!
			b := decode_f64_when_iv(ctx, case_id, 'float_arg')!
			iv_a := interval.point(a)!
			iv_b := interval.point(b)!
			bnd := interval.add(iv_a, iv_b, pol)!
			near_pol := interval.IntervalPolicy{
				rounding:        .nearest
				overflow_policy: .reject
				div_zero_policy: .reject
			}
			bnd_near := interval.add(iv_a, iv_b, near_pol)!
			lo_bits := math.f64_bits(bnd.interval().lo()!)
			hi_bits := math.f64_bits(bnd.interval().hi()!)
			guar_str := if bnd.is_enclosure_guaranteed() { 'true' } else { 'false' }
			near_str := if bnd_near.is_enclosure_guaranteed() { 'true' } else { 'false' }
			text_out = '0x${lo_bits:016x}:0x${hi_bits:016x}|guar=${guar_str}|near=${near_str}'
		}
		'mul_adversarial_and_quadrants' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_iv(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			iv_a := interval.new(sa[0], sa[1])!
			iv_b := interval.new(sb[0], sb[1])!
			prod := interval.mul(iv_a, iv_b, pol)!
			ze := interval.mul(interval.point(0.0)!, interval.entire(), ext)!
			items = []f64{cap: 4}
			items << prod.interval().lo()!
			items << prod.interval().hi()!
			items << ze.interval().lo()!
			items << ze.interval().hi()!

			r_a := interval.point(math.f64_from_bits(u64(0x0010000000000001)))!
			r_b := interval.point(math.f64_from_bits(u64(0x3ff0000000000001)))!
			r_p := interval.mul(r_a, r_b, pol)!
			s_a := interval.point(math.f64_from_bits(u64(1)))!
			s_b := interval.point(0.5)!
			s_p := interval.mul(s_a, s_b, pol)!
			r_lo := math.f64_bits(r_p.interval().lo()!)
			r_hi := math.f64_bits(r_p.interval().hi()!)
			s_lo := math.f64_bits(s_p.interval().lo()!)
			s_hi := math.f64_bits(s_p.interval().hi()!)
			text_out = 'res=0x${r_lo:016x}:0x${r_hi:016x}|sub=0x${s_lo:016x}:0x${s_hi:016x}'
		}
		'div_zero_reject' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_iv(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			iv_a := interval.new(sa[0], sa[1])!
			iv_b := interval.new(sb[0], sb[1])!
			if _ := interval.div(iv_a, iv_b, pol) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'div_extended_all_cases' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_iv(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			iv_a := interval.new(sa[0], sa[1])!
			iv_b := interval.new(sb[0], sb[1])!
			sb_split := interval.div_split(iv_a, iv_b, ext)!
			sb_pos := interval.div_split(iv_a, interval.new(0.0, 4.0)!, ext)!
			sb_neg := interval.div_split(iv_a, interval.new(-2.0, 0.0)!, ext)!
			sb_zz := interval.div_split(iv_a, interval.point(0.0)!, ext)!
			sp_str := if sb_split.is_split() { 'true' } else { 'false' }
			pos_str := if sb_pos.is_split() { 'true' } else { 'false' }
			neg_str := if sb_neg.is_split() { 'true' } else { 'false' }
			s_hi := sb_split.first().hi()!
			s_lo := sb_split.second().lo()!
			p_lo := sb_pos.first().lo()!
			p_hi := sb_pos.first().hi()!
			n_lo := sb_neg.first().lo()!
			n_hi := sb_neg.first().hi()!
			p_hi_str := if math.is_inf(p_hi, 1) { '+inf' } else { '${p_hi}' }
			n_lo_str := if math.is_inf(n_lo, -1) { '-inf' } else { '${n_lo}' }
			zz_str := if sb_zz.status() == .empty_domain { 'empty_domain' } else { 'other' }
			text_out = 'split=${sp_str}:${s_hi}:${s_lo}|pos=${pos_str}:${p_lo}:${p_hi_str}|neg=${neg_str}:${n_lo_str}:${n_hi}|zz=${zz_str}'
			unsafe {
				if p_hi_str != '+inf' {
					p_hi_str.free()
				}
				if n_lo_str != '-inf' {
					n_lo_str.free()
				}
			}
		}
		'square_tight' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			iv_a := interval.new(sa[0], sa[1])!
			sq := interval.square(iv_a, pol)!
			mm := interval.mul(iv_a, iv_a, pol)!
			items = []f64{cap: 4}
			items << sq.interval().lo()!
			items << sq.interval().hi()!
			items << mm.interval().lo()!
			items << mm.interval().hi()!
		}
		'sqrt_domain' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			iv_a := interval.new(sa[0], sa[1])!
			sq := interval.sqrt(iv_a, pol)!
			mut neg_err := ''
			if _ := interval.sqrt(interval.new(-1.0, 4.0)!, pol) {
			} else {
				neg_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			lo_bits := math.f64_bits(sq.interval().lo()!)
			hi_val := sq.interval().hi()!
			hi_str := if hi_val == f64(i64(hi_val)) { '${i64(hi_val)}' } else { '${hi_val}' }
			text_out = 'lo=0x${lo_bits:016x}|hi=${hi_str}|neg_err=${neg_err}'
			unsafe { hi_str.free() }
			unsafe { neg_err.free() }
		}
		'pow_int_bounds' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			iv_a := interval.new(sa[0], sa[1])!
			p2 := interval.pow_int(iv_a, 2, pol)!
			p3 := interval.pow_int(iv_a, 3, pol)!
			items = []f64{cap: 4}
			items << p2.interval().lo()!
			items << p2.interval().hi()!
			items << p3.interval().lo()!
			items << p3.interval().hi()!
			mut zz := ''
			if _ := interval.pow_int(interval.point(0.0)!, 0, pol) {
			} else {
				zz = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut zn := ''
			if _ := interval.pow_int(iv_a, -1, pol) {
			} else {
				zn = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'zero_zero=${zz}|zero_neg=${zn}'
			unsafe {
				zz.free()
				zn.free()
			}
		}
		'set_contains_midpoint' {
			a := interval.new(1.0, 4.0)!
			b := interval.new(2.0, 6.0)!
			h := interval.hull(a, b)!
			inter := interval.intersect(a, b)!
			items = []f64{cap: 4}
			items << h.lo()!
			items << h.hi()!
			items << inter.lo()!
			items << inter.hi()!
			inf_in := if interval.entire().contains(math.inf(1)) { 'true' } else { 'false' }
			sub_mid := interval.point(math.f64_from_bits(u64(1)))!.midpoint()!
			sub_bits := math.f64_bits(sub_mid)
			empty_abs := if interval.abs(interval.empty())!.is_empty() { 'true' } else { 'false' }
			text_out = 'inf_in=${inf_in}|sub_mid=0x${sub_bits:016x}|empty_abs=${empty_abs}'
		}
		'dot_and_newton' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_iv(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			x := interval.new(sa[0], sa[1])!
			mid := sa[2]
			f_mid := interval.point(sa[3])!
			df := interval.new(sb[0], sb[1])!
			ns := interval.newton_step(f_mid, df, x, mid, pol)!

			va := [interval.new(1.0, 2.0)!, interval.point(2.0)!]
			vb := [interval.new(1.0, 3.0)!, interval.new(2.0, 4.0)!]
			defer {
				unsafe {
					va.free()
					vb.free()
				}
			}
			d := interval.dot(va, vb, pol)!
			items = []f64{cap: 4}
			items << ns.interval().lo()!
			items << ns.interval().hi()!
			items << d.interval().lo()!
			items << d.interval().hi()!

			mut rej := ''
			if _ := interval.newton_step(f_mid, interval.new(-1.0, 1.0)!, x, mid, pol) {
			} else {
				rej = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'reject_zero_df=${rej}'
			unsafe { rej.free() }
		}
		'uncertainty_asymmetric' {
			sa := decode_f64_list_iv(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_iv(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			ua := interval.new_uncertainty_asymmetric(sa[0], sa[1], sa[2], .worst_case_interval)!
			ub := interval.new_uncertainty_asymmetric(sb[0], sb[1], sb[2], .worst_case_interval)!
			usub := ua.combine_sub(ub, .reject)!
			uadd := ua.combine_add(ub, .reject)!
			items = []f64{cap: 6}
			items << usub.nominal()
			items << usub.lower_bound()
			items << usub.upper_bound()
			items << uadd.nominal()
			items << uadd.lower_bound()
			items << uadd.upper_bound()

			urss := interval.new_uncertainty_symmetric(1.0, 0.5, .quadrature_rss)!
			mut rss_code := ''
			if _ := urss.to_interval(.reject) {
			} else {
				rss_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut mis_code := ''
			if _ := ua.combine_add(urss, .reject) {
			} else {
				mis_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			p_in := [urss]
			p_parts1 := [-1.0]
			p_parts2 := [-1.0, 2.0]
			defer {
				unsafe {
					p_in.free()
					p_parts1.free()
					p_parts2.free()
				}
			}
			mut wc_code := ''
			if _ := interval.propagate_linear(1.0, p_parts1, p_in, .worst_case_interval,
				.reject)
			{
			} else {
				wc_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut len_code := ''
			if _ := interval.propagate_linear(1.0, p_parts2, p_in, .linear_first_order,
				.reject)
			{
			} else {
				len_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'rss_to_iv=${rss_code}|mismatch=${mis_code}|prop_wc=${wc_code}|len=${len_code}'
			unsafe {
				rss_code.free()
				mis_code.free()
				wc_code.free()
				len_code.free()
			}
		}
		'interval_zero_and_overflow' {
			mut pol_code := ''
			if _ := (interval.IntervalPolicy{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				pol_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			if _ := (interval.Interval{}).lo() {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut inv_code := ''
			if _ := interval.new(2.0, 1.0) {
			} else {
				inv_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut empty_code := ''
			if _ := interval.empty().lo() {
			} else {
				empty_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			big := interval.point(math.f64_from_bits(u64(0x7fefffffffffffff)))!
			mut ovf_rej := ''
			if _ := interval.add(big, big, pol) {
			} else {
				ovf_rej = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			ovf_ext_b := interval.add(big, big, ext)!
			ovf_ext := if ovf_ext_b.status() == .overflow_extended {
				'overflow_extended'
			} else {
				'other'
			}
			text_out = 'pol=${pol_code}|uninit=${uninit_code}|inv=${inv_code}|empty=${empty_code}|ovf_rej=${ovf_rej}|ovf_ext=${ovf_ext}'
			unsafe {
				pol_code.free()
				uninit_code.free()
				inv_code.free()
				empty_code.free()
				ovf_rej.free()
			}
		}
		else {
			return error('unsupported science-interval operation: ${op}')
		}
	}

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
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

fn test_science_interval_contract() ! {
	cases := [
		'outward-add-sub-bit-pinned-and-nearest-non-enclosing',
		'outward-mul-residual-underflow-subnormal-and-zero-entire',
		'outward-div-and-zero-reject',
		'extended-div-split-interior-endpoint-and-zero-zero',
		'square-tighter-than-self-mul',
		'sqrt-bit-pinned-outward-and-negative-domain-reject',
		'pow-int-even-odd-and-zero-domain',
		'set-algebra-finite-contains-and-subnormal-midpoint',
		'dot-and-interval-newton-exact-endpoints',
		'uncertainty-asymmetric-sub-negative-partial-and-rss-reject',
		'overflow-saturate-vs-reject-and-zero-value-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'science-interval'
		test:     'tools.drift.tests.science_interval_drift_test#test_science_interval_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_interval_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
