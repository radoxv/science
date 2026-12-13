# Module `science.interval`

`import science.interval`

Pure-value (0 heap allocations) IEEE-754 `f64` interval arithmetic with
software-verified outward rounding, explicit overflow and division-by-zero
policies, interval Newton contraction, and deterministic `Uncertainty`
strictly separated from probabilistic error distributions.

## Error Codes (`231500..231999`)

| Constant | Code | Category | Trigger |
| --- | --- | --- | --- |
| `err_invalid_policy` | `231501` | `invalid_input` | `.unset` rounding, overflow, division-by-zero, or uncertainty method |
| `err_uninitialized` | `231502` | `invalid_input` | Zero-value `Interval{}` or `Uncertainty{}` passed to operations |
| `err_invalid_bounds` | `231503` | `invalid_input` | `NaN` endpoint, `lo > hi`, negative radius, or non-finite where bounded required |
| `err_empty_interval` | `231504` | `invalid_input` | Querying `lo()`, `hi()`, `midpoint()`, `width()`, `radius()`, `mig()`, or `mag()` on an empty interval |
| `err_division_by_zero` | `231505` | `invalid_input` | Dividing by an interval containing `0.0` under `DivZeroPolicy.reject` |
| `err_overflow` | `231506` | `invalid_input` | Result exceeds finite `f64` range under `OverflowPolicy.reject` |
| `err_domain_error` | `231507` | `invalid_input` | Negative domain in `sqrt`, `0^0` or `0^-k` in `pow_int`, or non-positive scale |
| `err_method_mismatch` | `231508` | `conflict` | Combining mismatched `UncertaintyMethod` values or calling `to_interval()` on a non-enclosing method |
| `err_length_mismatch` | `231509` | `invalid_input` | Mismatched slice lengths in `dot` or `propagate_linear` |

## Software-Verified Directed Rounding

`science.interval` never calls C `fesetround`, which is non-portable across
optimizing compilers and mutates thread-local FPU state. Soundness requires
standard IEEE-754 binary64 round-to-nearest-even CPU mode compiled with
`-ffp-contract=off`, without `-ffast-math`, and without x87 80-bit double
rounding:

- **Bit-exact ULP stepping:** `next_down(x f64) f64` and `next_up(x f64) f64`
  operate directly on IEEE-754 `u64` bit patterns (`math.f64_bits` /
  `math.f64_from_bits`), handling `-0.0`, `+0.0`, subnormals, `max_f64`, and
  infinities consistently on Linux and Windows.
- **Addition & subtraction:** Knuth's error-free `TwoSum` computes exact
  $(s, e)$ with $a + b = s + e$; if $e > 0$, downward is $s$ and upward is
  `next_up(s)`; if $e < 0$, downward is `next_down(s)` and upward is $s$;
  if $e = 0$, the result is exact (0-ULP inflation). Positive finite overflow
  rounds down to `max_f64` and up to `+Inf`; negative finite overflow rounds
  down to `-Inf` and up to `-max_f64`.
- **Multiplication:** uses `math.fma(a, b, -p)` matching `kernels.numeric`.
  Whenever the residual can underflow (`|p| < 2^-969` or `p == 0` with
  non-zero operands, e.g. `0x1.0000000000001p-1022 * 0x1.0000000000001p+0`),
  operands are scaled up by exact power-of-two `2^512` before computing
  `(p_s, e_s)` and comparing against `p * 2^1024`, preserving exact 1-ULP tight
  enclosure across all normal, residual-underflow, and subnormal products.
- **Division & square root:** residual checks $a - q \cdot b$ and $x - r^2$
  using `math.fma` (with power-of-two scaling when residuals can underflow)
  determine the exact rounding sign. Scalar helpers `div_down`/`div_up` return
  `NaN` when `b == 0.0`, and `sqrt_down`/`sqrt_up` return `NaN` when `x < 0.0`.
- **Per-endpoint overflow semantics:** finite overflow is tracked per scalar
  endpoint (independent of whether another endpoint or operand is already
  `±Inf`) based on whether the exact real endpoint exceeds `[-max_f64, max_f64]`.
  Under `OverflowPolicy.reject`, any overflowing finite endpoint returns
  `err_overflow` (`231506`) across `.outward`, `.nearest`, and `.inward`
  (never `err_invalid_bounds`). Under `OverflowPolicy.saturate_inf`, `.outward`
  saturates to `[max_f64, +Inf]` / `[-Inf, -max_f64]` with `.overflow_extended`,
  `.nearest` clamps degenerate `[+Inf, +Inf]` / `[-Inf, -Inf]` bounds to
  `[max_f64, +Inf]` / `[-Inf, -max_f64]` with `.non_enclosing`, and `.inward`
  returns `empty()` with `.empty_domain` when no representable non-empty inner
  interval exists. `pow_int` uses normalized 106-bit double-double arithmetic
  for powers and negative powers to avoid spurious intermediate overflow/underflow.

## Public Types and Operations

- **`RoundingMode`**: `.unset`, `.outward`, `.inward`, `.nearest`.
- **`OverflowPolicy`**: `.unset`, `.reject`, `.saturate_inf`.
- **`DivZeroPolicy`**: `.unset`, `.reject`, `.extended`.
- **`EnclosureStatus`**: `.unset`, `.exact`, `.enclosed`, `.overflow_extended`,
  `.empty_domain` (produced when an extended operation such as `a / [0, 0]` or
  `.inward` endpoint inversion yields the empty set), `.non_enclosing`.
- **`IntervalPolicy`** (`validate() !`, `strict_outward_policy()`,
  `extended_outward_policy()`): `{ rounding, overflow_policy, div_zero_policy }`.
- **`Interval`**: zero value `Interval{}` is uninitialized (`is_valid() == false`).
  Constructors: `new(lo, hi) !`, `new_extended(lo, hi) !`, `point(x) !`,
  `empty()`, `entire()`, `from_mid_rad(mid, rad, policy) !Bound`.
  Predicates/metrics: `is_valid()`, `is_empty()`, `is_point()`, `is_bounded()`,
  `lo() !`, `hi() !`, `midpoint() !` (guaranteed `iv.contains(m)` for every
  finite non-empty interval including subnormals), `width() !`, `radius() !`,
  `mig() !`, `mag() !`, `contains(x)` (finite reals only; always `false` for
  `NaN`, `+Inf`, `-Inf`), `contains_zero()`, `subset_of(other)`,
  `overlaps(other)`, `equal(other)`.
  Set operations: `hull(a, b) !Interval`, `intersect(a, b) !Interval`.
- **`Bound`** & **`SplitBound`**: opaque value types with private fields so
  external callers cannot forge `is_enclosure_guaranteed()`. Expose read-only
  accessors (`interval()`, `first()`, `second()`, `is_split()`, `rounding()`,
  `status()`, `overflowed()`, `division_by_zero()`, `is_enclosure_guaranteed()`).
- **Arithmetic:** `add`, `sub`, `neg`, `mul` (`[0, 0] * entire() = [0, 0]`),
  `div`, `div_split` (returns `!SplitBound`: `[1,2]/[0,4] -> [0.25,+Inf]`
  unsplit, `[1,2]/[-2,0] -> [-Inf,-0.5]` unsplit, `a/[0,0] -> empty()` with
  `.empty_domain`, interior zero splits into two disjoint intervals),
  `square`, `sqrt`, `pow_int`, `abs`, `dot`, and `newton_step` (returns
  `!Bound`, strictly honoring `policy.div_zero_policy`).
- **`UncertaintyMethod`**: `.unset`, `.worst_case_interval`,
  `.linear_first_order`, `.quadrature_rss`.
- **`Uncertainty`**: deterministic nominal + asymmetric/symmetric bounds
  (`new_uncertainty_symmetric`, `new_uncertainty_asymmetric`,
  `uncertainty_from_interval`) tagged with `UncertaintyMethod`.
  `to_interval(overflow_policy) !Interval` succeeds **only** for
  `.worst_case_interval`; `combine_add`/`combine_sub`/`combine_mul` and
  `propagate_linear` take explicit `OverflowPolicy`, preserve asymmetric sides
  (swapping on subtraction or negative partials), and reject producing
  `.worst_case_interval` from linear/RSS propagation.
