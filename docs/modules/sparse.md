# Module `science.sparse`

`import science.sparse`

Explicit-policy compressed sparse linear algebra (`Csr`, `Csc`, `Coo`,
`SellMatrix`), bounded triplet assembly (`SparseBuilder`), dense
`tensor.Tensor[f64]` interop, sparse matrix norms, and algebraic
preconditioners (`Preconditioner`).

## Error Codes (`230500..230999`)

| Constant | Code | Category | Trigger |
| --- | --- | --- | --- |
| `err_invalid_policy` | `230501` | `invalid_input` | `.unset` policy enum, invalid tolerance, invalid `omega` |
| `err_uninitialized` | `230502` | `invalid_input` | Zero-value or destroyed `Coo`, `Csr`, `Csc`, `SellMatrix`, `SparseBuilder`, `Preconditioner` |
| `err_invalid_shape` | `230503` | `invalid_input` | Non-positive dimensions or non-square matrix where square is required |
| `err_out_of_bounds` | `230504` | `invalid_input` | Row, column, or entry index outside `[0, dim)` |
| `err_invalid_structure` | `230505` | `invalid_input` | Non-monotonic offsets, `ptr[0] != 0`, `ptr[end] != nnz`, unsorted or duplicate indices in CSR/CSC |
| `err_duplicate_entry` | `230506` | `conflict` | Duplicate `(row, col)` entry under `DuplicatePolicy.reject` |
| `err_nan_or_inf` | `230507` | `invalid_input` | Non-finite value or result under `kernels.NanPolicy.reject` |
| `err_shape_mismatch` | `230508` | `invalid_input` | Incompatible vector, matrix, or destination lengths |
| `err_overlap_denied` | `230509` | `conflict` | Overlapping `x` and `dst` under `memory.AliasPolicy.forbid_overlap` |
| `err_singular_pivot` | `230510` | `invalid_input` | Missing or `|diag| <= pivot_tol` diagonal entry in Jacobi, SSOR, or ILU(0) |
| `err_limit_exceeded` | `230511` | `limit_exceeded` | Builder `max_entries`, `max_sell_slice_height`, or `resources.Budget` exceeded |
| `err_overflow` | `230512` | `invalid_input` | Checked integer/byte multiplication overflow |
| `err_allocation_failed` | `230513` | `unavailable` | Backing buffer allocation failed |
| `err_unsupported_device` | `230514` | `unsupported` | Non-CPU `tensor.TensorView[f64]` passed to `from_dense` |

## Public Types and Policies

- **`DuplicatePolicy`**: `.unset`, `.sum`, `.replace`, `.reject`
- **`ZeroDropPolicy`**: `.unset`, `.keep`, `.drop_exact_zero`, `.drop_below_tol`
- **`PreconditionerKind`**: `.unset`, `.identity`, `.jacobi`, `.ssor`, `.ilu0`
- **`Triplet`**: `{ row int, col int, val f64 }`
- **`BuilderConfig`** (`validate() !`, `strict_builder_config(rows, cols, max_entries) !`):
  `rows`, `cols`, `max_entries`, `duplicate_policy`, `zero_drop`, `drop_tol`,
  `nan_policy`.
- **`SpMvConfig`** (`validate() !`, `strict_spmv_config()`):
  `fp_mode`, `nan_policy`, `alias_policy`, `alpha`, `beta`.
- **`max_sell_slice_height`**: explicit upper ceiling (`64`) on
  `SellConfig.slice_height` (`C`).
- **`SellConfig`** (`validate() !`, `strict_sell_config(slice_height, sort_window) !`):
  `slice_height` (`C` rows per column-major slice), `sort_window` (`sigma`
  local descending row-length sorting window; `1` preserves original row order).
- **`PreconditionerConfig`** (`validate() !`, `strict_jacobi_config(pivot_tol) !`,
  `strict_ilu0_config(pivot_tol) !`, `strict_ssor_config(omega, pivot_tol) !`):
  `kind`, `pivot_tol`, `omega`, `nan_policy`.

## Operations and Invariants

- **`SparseBuilder`**: bounded triplet staging (`new_sparse_builder`,
  `new_sparse_builder_with_budget`). `add(row, col, val) !` and
  `add_triplets(entries) !` validate bounds, finiteness, and capacity before
  mutating (error-atomic). `build_coo() !` snapshots staged triplets without
  mutating the builder (normalization happens in `build_csr()`, `build_csc()`,
  `Coo.to_csr()`, and `Coo.to_csc()`).   `build_csr() !` and `build_csc() !` normalize without mutating the builder
  via degree counting, prefix sum, insertion-order scatter, and per-row/column
  stable sorting ($O(\text{rows} + \text{nnz} + \sum_i d_i \log d_i)$ for CSR,
  $O(\text{cols} + \text{nnz} + \sum_j d_j \log d_j)$ for CSC) in strict order:
  **(1)** resolve duplicates in insertion order, **(2)** validate aggregate
  finiteness under `nan_policy`, **(3)** apply `zero_drop` (`val == 0.0` for
  `.drop_exact_zero`, `|val| <= drop_tol` for `.drop_below_tol`).
- **`Coo`**: explicit `(row, col, val)` triplet container with `rows()`,
  `cols()`, `nnz()`, `at_entry(i) !`, `is_sorted_row_major()`,
  `has_duplicates()`, `to_csr(...) !`, `to_csc(...) !` (using the same
  $O(\text{major} + \text{nnz} + \sum_i d_i \log d_i)$ counting + prefix-sum +
  per-bucket stable sort normalization), `to_dense(dup, order) !`.
- **`Csr`**: row-compressed matrix (`row_ptr`, `col_idx`, `values`) enforcing
  strictly ascending unique column indices per row and monotonic offsets
  (zero-entry `nnz == 0` matrices are valid and do not allocate entry buffers).
  Supports `new_csr(...) !`, `new_csr_from_dense(view, drop_tol, nan_policy) !`,
  `new_symmetric_tridiagonal_csr(n, diagonal, off_diagonal) !` (finite constant coefficients),
  `get(row, col) !f64` ($O(\log \text{deg})$ binary search),
  `diagonal_into(mut dst) !`, `copy_row_into(mut dst_cols, mut dst_vals, row) !int`,
  `mul_vec_into(x, mut dst, cfg) !` (when `cfg.beta == 0.0` including `-0.0`,
  overwrites `dst` without reading prior `dst` values),
  `mul_vec(x, cfg) !tensor.Tensor[f64]`,
  `mul_trans_vec_into(x, mut dst, cfg) !`, `residual_l2(x, b, nan_policy) !f64`,
  `norm(kind, nan_policy) !f64`, `transpose() !Csr`, `to_csc() !Csc`,
  `to_coo() !Coo`, `to_dense(order) !tensor.Tensor[f64]`, `size_bytes() u64`.
- **`Csc`**: column-compressed matrix (`col_ptr`, `row_idx`, `values`)
  enforcing strictly ascending unique row indices per column and monotonic
  offsets. Supports `new_csc(...) !`, `get(row, col) !f64`,
  `mul_vec_into(x, mut dst, cfg) !`, `mul_vec(x, cfg) !tensor.Tensor[f64]`,
  `to_csr() !Csr`, `to_dense(order) !tensor.Tensor[f64]`, `size_bytes() u64`.
- **`SellMatrix`**: additive SELL-C-sigma matrix constructed via
  `new_sell_from_csr(src &Csr, cfg SellConfig) !SellMatrix` without mutating
  `src`. Packs slices of `C` rows column-major with 32-bit `i32` column indices
  and optional local descending row-length sorting across windows of `sigma`
  rows (`sigma == 1` omits permutation buffers; `nnz == 0` omits entry buffers).
  Strictly preserves ascending intra-row column order and skips all padding
  slots (never computing `0.0 * x` on padded lanes), delivering bit-exact
  parity with `Csr.mul_vec_into` and `Csr.mul_trans_vec_into` across both
  `.strict` and `.approx` modes and `.reject`/`.propagate` NaN policies (under
  standard IEEE-754 binary64 evaluation with `-ffp-contract=off`, matching
  `Makefile`). Worst-case padded slot count is bounded by
  $C \cdot \sum_s \max_{r \in s} d_r$ (checked against `max_int` overflow; choose
  `sort_window > 1`, e.g. `64` or `256`, on skewed/power-law matrices to bound
  `padding_ratio()`).
  Supports `rows()`, `cols()`, `nnz()`, `slice_height()`, `sort_window()`,
  `slice_count()`, `stored_slots()`, `padding_ratio()`, `size_bytes()`,
  `get(row, col) !f64`, `mul_vec_into(x, mut dst, cfg) !`,
  `mul_vec(x, cfg) !tensor.Tensor[f64]`,
  `mul_trans_vec_into(x, mut dst, cfg) !`, `to_csr() !Csr`, `destroy()`.
- **`Preconditioner`**: `new_preconditioner(a &Csr, cfg) !Preconditioner`,
  `apply_into(r, mut dst, alias_policy) !`, `kind()`, `dim()`, `min_pivot()`.
  - `.identity`: `dst = r` (square `A` required).
  - `.jacobi`: diagonal inverse $D^{-1} r$; fails with `err_singular_pivot` if
    any diagonal is missing or $|a_{ii}| \le \text{pivot\_tol}$.
  - `.ssor`: symmetric successive over-relaxation with explicit
    $0 < \omega < 2$: forward sweep $(D/\omega + L)$, diagonal scaling
    $((2-\omega)/\omega) D$, backward sweep $(D/\omega + U)$.
  - `.ilu0`: zero-fill incomplete LU factorization preserving the sparsity
    pattern of `A`; fails with `err_singular_pivot` if any factorized pivot
    satisfies $|u_{ii}| \le \text{pivot\_tol}$.

## Ownership

`SparseBuilder`, `Coo`, `Csr`, `Csc`, `SellMatrix`, and `Preconditioner` are
single-owner types with idempotent `destroy()`. `mul_vec` and `to_dense` return
owned `tensor.Tensor[f64]` values whose callers must call `destroy()`.
