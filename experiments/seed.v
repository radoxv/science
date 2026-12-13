module experiments

import base.errors
import kernels.random

// Seed pairs a 128-bit `kernels.random.Seed` with an explicit versioned
// `kernels.random.Algorithm` for reproducible simulation streams and child
// derivation per `(trial_index, replicate_index)`. Zero value fails closed.
// Pure value type (0 heap allocations).
pub struct Seed {
	raw         random.Seed
	algo        random.Algorithm
	initialized bool
}

// new_seed constructs a validated versioned Seed from raw and algo.
pub fn new_seed(raw random.Seed, algo random.Algorithm) !Seed {
	if algo == .unset {
		return errors.new_literal(err_invalid_seed, .invalid_input, 'unset prng algorithm in Seed')
	}
	return Seed{
		raw:         raw
		algo:        algo
		initialized: true
	}
}

// is_valid reports whether s holds a validated Seed.
pub fn (s Seed) is_valid() bool {
	return s.initialized && s.algo != .unset
}

// raw_seed returns the underlying 128-bit `kernels.random.Seed`.
pub fn (s Seed) raw_seed() random.Seed {
	return if s.is_valid() { s.raw } else { random.Seed{} }
}

// algorithm returns the versioned `kernels.random.Algorithm` (`.unset` if invalid).
pub fn (s Seed) algorithm() random.Algorithm {
	return if s.is_valid() { s.algo } else { .unset }
}

// version_tag returns the canonical static version label of `s.algorithm()`.
pub fn (s Seed) version_tag() string {
	return match s.algo {
		.pcg32_v1 { 'pcg32_v1' }
		.xoshiro256ss_v1 { 'xoshiro256ss_v1' }
		.unset { 'unset' }
	}
}

// derive deterministically computes a distinct child Seed for `(trial_index, replicate_index)`
// using documented SplitMix64 domain-separated mixing while preserving `s.algorithm()`.
pub fn (s Seed) derive(trial_index u64, replicate_index u64) !Seed {
	if !s.is_valid() {
		return errors.new_literal(err_invalid_seed, .invalid_input, 'uninitialized seed')
	}
	k := u64(s.algo) * u64(0x9e3779b97f4a7c15)
	lo := sm64((s.raw.lo ^ k ^ (trial_index * u64(0xbf58476d1ce4e5b9))) + u64(0x9e3779b97f4a7c15))
	hi := sm64((s.raw.hi ^ lo ^ (replicate_index * u64(0x94d049bb133111eb))) + u64(0x9e3779b97f4a7c15))
	return Seed{
		raw:         random.Seed{
			lo: lo
			hi: hi
		}
		algo:        s.algo
		initialized: true
	}
}

@[inline]
fn sm64(x u64) u64 {
	y := (x ^ (x >> 30)) * u64(0xbf58476d1ce4e5b9)
	z := (y ^ (y >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

// new_rng instantiates a fresh deterministic `kernels.random.Rng` from s.
pub fn (s Seed) new_rng() !random.Rng {
	if !s.is_valid() {
		return errors.new_literal(err_invalid_seed, .invalid_input, 'uninitialized seed')
	}
	return random.seeded(s.raw, s.algo) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_seed, .invalid_input, 'failed to seed prng')
	}
}
