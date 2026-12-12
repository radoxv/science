// Module science is the root package entry point of radoxv/science, a Phase 07
// scientific computing library for V providing explicit-policy sparse linear
// algebra (`science.sparse`), ODE/PDE and iterative/constrained solvers
// (`science.solvers`), verified outward-rounded interval arithmetic
// (`science.interval`), compressed graphs (`science.graph`), and reproducible
// experiments with lineage (`science.experiments`).
module science

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// error_range_min is the inclusive lower bound of the error code block assigned
// to radoxv/science in the V6 ecosystem registry.
pub const error_range_min = 230000

// error_range_max is the inclusive upper bound of the error code block assigned
// to radoxv/science in the V6 ecosystem registry.
pub const error_range_max = 232999
