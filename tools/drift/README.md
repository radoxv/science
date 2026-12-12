# DRIFT Tooling for `radoxv/science`

- `cli-version` pins the DRIFT CLI release used by CI (`drift check .drift`).
- `revision` pins the upstream DRIFT commit reference.
- `bridges/drift_v/` contains the vendored V test bridge verified by
  `bridges/drift_v/PROVENANCE.sha256` (`make bridge-provenance`).
- `tests/` contains bridge tests exercising the real `science.{sparse,solvers,interval,graph,experiments}`
  modules against `.drift/contracts/science-*.toml`.
- `run-drift.sh` executes an isolated local pilot or release gate run under
  `.drift-work/run.<timestamp>.<pid>/` using the owner-authenticated CLI in
  `tools/drift/cli.sha256`.
- Never self-approve contracts or hand-edit `[approval]`, `*.jsonl`, or
  `*.meta.json` proof artifacts.
