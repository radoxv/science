# Module `science`

Import: `import science`
Source: `science.v`
Error codes: `230000..232999`

## Responsibility

Root package entry point of `radoxv/science`, grouping five submodules:
`science.sparse`, `science.solvers`, `science.interval`, `science.graph`,
and `science.experiments`.

## Public API

- `pub const version` — library release version matching `v.mod`.
- `pub const error_range_min` — inclusive lower bound of the module error code block.
- `pub const error_range_max` — inclusive upper bound of the module error code block.

## Key Invariants

- `science.solvers` depends on `science.sparse`; all other submodules are leaves relative to each other.
- Supports both default GC and `-gc none`.
- Detailed contracts and APIs live in each submodule document under `docs/modules/`.
