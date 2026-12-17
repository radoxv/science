# Module `science.solvers`

`import science.solvers`

Explicit-policy iterative sparse linear solvers (`LinearSolver`), ordinary
differential equation integrators (`OdeProblem`, `Integrator`), 1D elliptic
boundary-value solver (`Poisson1dProblem`), and Augmented Lagrangian
constrained nonlinear optimization (`ConstrainedProblem`) built directly over
`science.sparse`, `linalg`, and `linalg.optimize`.

## Error Codes (`231000..231499`)

| Constant | Code | Category | Trigger |
| --- | --- | --- | --- |
| `err_invalid_policy` | `231001` | `invalid_input` | `.unset` enum, non-positive budget/step/restart, invalid parameter |
| `err_uninitialized` | `231002` | `invalid_input` | Zero-value or destroyed problem, solution, or solver |
| `err_invalid_problem` | `231003` | `invalid_input` | Invalid domain (`t_end <= t0`, `x1 <= x0`), empty state, invalid bounds |
| `err_invalid_tolerance` | `231004` | `invalid_input` | Negative, non-finite, or both-zero `(abs_tol, rel_tol)` |
| `err_shape_mismatch` | `231005` | `invalid_input` | Incompatible matrix/vector/state/destination dimensions |
| `err_nan_or_inf` | `231006` | `invalid_input` | Non-finite input or intermediate under `.reject` |
| `err_overlap_denied` | `231007` | `conflict` | Overlapping `b` and `dst` under `.forbid_overlap` |
| `err_nil_callback` | `231008` | `invalid_input` | Nil RHS, objective, or constraint callback |
| `err_callback_failed` | `231009` | `unavailable` | User callback returned an error (original error destroyed and mapped) |
| `err_no_solution` | `231010` | `invalid_input` | Extracting solution values when `SolveStatus` does not permit one |
| `err_limit_exceeded` | `231011` | `limit_exceeded` | Budget or configured capacity ceiling exceeded |
| `err_overflow` | `231012` | `invalid_input` | Integer or size arithmetic overflow |
| `err_allocation_failed` | `231013` | `unavailable` | Backing buffer allocation failed |
| `err_singular_system` | `231014` | `invalid_input` | Singular linear or Newton Jacobian system |

## Shared Core Types

- **`Tolerance`**: `{ abs_tol f64, rel_tol f64 }` with `validate() !`
  (`abs_tol >= 0`, `rel_tol >= 0`, `abs_tol > 0 || rel_tol > 0`, finite) and
  `is_satisfied(err f64, scale f64) bool`.
- **`SolveStatus`**: `.unset`, `.converged`, `.max_iterations`, `.max_steps`,
  `.step_underflow`, `.stagnated`, `.breakdown`, `.singular`, `.not_spd`,
  `.canceled`, `.deadline_exceeded`, `.non_finite`.
- **`SolveReport`**: diagnostic value struct recording `status`, `iterations`,
  `evaluations`, `accepted_steps`, `rejected_steps`, `residual_l2`,
  `rel_residual`, `max_constraint_violation`, `final_time`, `final_step`, and
  `has_solution() bool`.

## Iterative Sparse Linear Solvers

- **`LinearSolverMethod`**: `.unset`, `.cg`, `.bicgstab`, `.gmres`.
- **`LinearSolveConfig`** (`validate() !`, `strict_cg_config(max_iters, tol) !`,
  `strict_bicgstab_config(max_iters, tol) !`,
  `strict_gmres_config(max_iters, restart_dim, tol) !`):
  `method`, `max_iters`, `restart_dim`, `tol`, `fp_mode`, `nan_policy`,
  `alias_policy`, `initial_guess_mode` (`InitialGuessMode`: `.unset`,
  `.zero`, `.from_dst`).
- **`LinearSolver`**: `new_linear_solver(cfg) !LinearSolver`,
  `solve_into(ctx, a &sparse.Csr, b []f64, mut dst []f64) !SolveReport`,
  `solve_preconditioned_into(ctx, a &sparse.Csr, precond &sparse.Preconditioner, b []f64, mut dst []f64) !SolveReport`,
  plus free convenience `solve_linear_into(...) !SolveReport`.
- All linear solvers check `ctx.check()` every iteration, stage updates
  privately, commit `dst` **only** when `status == .converged` (leaving `dst`
  bit-for-bit unchanged on `.max_iterations`, `.not_spd`, `.canceled`,
  `.deadline_exceeded`, or any error), and verify the true unpreconditioned
  residual `||b - A*x||_2`. `.cg` reports `.not_spd` whenever non-positive
  curvature $p^T A p \le 0$ is detected along explored Krylov directions.

## ODE Integrators

- **`TimeUnit`**: `.unset`, `.dimensionless`, `.seconds`, `.milliseconds`.
- **`IntegratorMethod`**: `.unset`, `.rk4`, `.rk45_dormand_prince`,
  `.implicit_euler`.
- **`OdeRhsFn`**: `fn (t f64, y []f64, mut dydt []f64, user_data voidptr) !`
- **`OdeProblem`**: `new_ode_problem(t0, t_end, unit, y0, rhs, user_data) !OdeProblem`
  (forward-only `t_end > t0`; single-owner, `destroy()`).
- **`IntegratorConfig`** (`validate() !`, `strict_rk4_config(...) !`,
  `strict_rk45_config(...) !`, `strict_implicit_euler_config(...) !`):
  `method`, `initial_step`, `min_step`, `max_step`, `max_steps`, `tol`
  (must be zero `Tolerance{}` for fixed-step `.rk4`), `newton_max_iters`,
  `newton_fd_step`, `record_trajectory`, `max_saved_points`, `nan_policy`.
  Fixed-step methods permit one clipped final step `t_end - t <= initial_step`
  to land cleanly on `t_end`, reporting `.step_underflow` if `t + h == t`.
- **`Integrator`**: `new_integrator(cfg) !Integrator`,
  `solve(ctx, problem &OdeProblem) !OdeSolution`.
  - `.rk4`: fixed-step 4th-order Runge-Kutta.
  - `.rk45_dormand_prince`: adaptive 5(4) Dormand-Prince with explicit step
    clamping `[min_step, max_step]`, error scaling `abs_tol + rel_tol * max(|y|, |y_new|)`,
    and explicit `.step_underflow` / `.max_steps` termination.
  - `.implicit_euler`: A-stable backward Euler solving
    $y_{n+1} - h f(t_{n+1}, y_{n+1}) = y_n$ via Newton-Raphson with finite-difference
    Jacobian and dense `linalg.lu` factorization. Convergence requires the exact
    compensated residual $||y_{n+1} - y_n - h f(t_{n+1}, y_{n+1})||_\infty$ to
    satisfy `tol` (for scalar `n == 1` continuous RHS `f`, IVT sign-bracketed root
    certification within `tol` handles the float64 representational floor; for
    coupled `n > 1` stiff systems, strict residual convergence is required and steps
    where `tol` sits below the float64 residual quantization floor — e.g.
    $h \cdot \lambda \gtrsim 3 \times 10^8$ at `tol = 1e-8`, $||y|| \sim 1$ — fail
    closed with `.breakdown` rather than returning an uncertified `.converged`, so
    loosen `tol` above $h \cdot ||J|| \cdot \varepsilon \cdot ||y||$ or shrink `h`).
- **`OdeSolution`**: owns `report()`, final state `copy_final_state_into(mut dst) !int`,
  and recorded trajectory (`point_count()`, `time_at(i) !f64`,
  `copy_state_at_into(mut dst, i) !int`), idempotent `destroy()`. When
  `record_trajectory` is true and accepted points exceed `max_saved_points`, the
  final slot (`max_saved_points - 1`) always retains the latest accepted `(t, y)`
  state (endpoint preserved, intermediate points past `max_saved_points - 1`
  overwritten).

## 1D Dirichlet Poisson BVP

- **`Poisson1dRhsFn`**: `fn (x f64, user_data voidptr) !f64`
- **`Poisson1dProblem`**: `{ x0 f64, x1 f64, u_left f64, u_right f64, interior_nodes int, rhs Poisson1dRhsFn, user_data voidptr }` (`validate() !` enforces `N + 2` and `3*N - 2` within `max_int`, failing with `err_overflow` on overflow).
- `assemble_poisson_1d_into(prob Poisson1dProblem, mut dst []f64) !sparse.Csr` and
  `solve_poisson_1d(ctx, prob Poisson1dProblem, linear_cfg LinearSolveConfig) !Poisson1dSolution`
  discretize $-u''(x) = f(x)$ on uniform grid spacing $h = (x_1 - x_0)/(N+1)$
  into a symmetric positive definite tridiagonal `sparse.Csr` and solve it
  using `LinearSolver`.

## Constrained Nonlinear Optimization (Augmented Lagrangian)

- **`ConstraintRelation`**: `.unset`, `.eq`, `.le`.
- **`ConstrainedEvalFn`**: evaluates objective $f(x)$, gradient $\nabla f(x)$,
  constraint values $c(x)$, and constraint Jacobian $J_c(x)$.
- **`ConstrainedProblem`** (`relations.len > 0` required; empty `relations`
  fails closed with `err_invalid_problem`) + **`ConstrainedConfig`** (`validate() !`,
  `strict_constrained_config(...) !`): solves
  $\min_{l \le x \le u} f(x)$ subject to $c_i(x) = 0$ or $c_i(x) \le 0$ via
  an outer Augmented Lagrangian multiplier/penalty loop delegating each
  box-constrained inner subproblem to `linalg.optimize.Solver` (`new_box_objective`,
  L-BFGS / projected gradient) with cooperative `bctx.Context` cancellation.
  Inner subproblems use `step_tol = 1e-12`, `armijo_c1 = 1e-4`,
  `backtrack_ratio = 0.5`, `initial_step = 1.0`,
  `approx_grad_tol = max(inner_grad_tol, 1e-2)`, `history_size = 10` (for `.lbfgs`,
  `0` otherwise), and outer KKT tolerance
  `max(inner_grad_tol * 1000.0, constraint_tol.abs_tol)`.
  `strict_constrained_config(max_outer_iters, tol)` sets `initial_penalty = 10.0`,
  `penalty_scale = 5.0`, `max_penalty = 1e8`, `inner_method = .gradient_descent`,
  `inner_max_iters = 400`, `inner_max_evals = 2000`, `inner_grad_tol = 1e-9`,
  `nan_policy = .reject`.
