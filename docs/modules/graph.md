# Module `science.graph`

`import science.graph`

Compressed Sparse Row graphs (`CsrGraph`) with graph-scoped `NodeId` handles,
explicit directedness and edge-weight policies, `Topology` snapshots, bounded
working `Frontier` (`collections.queue.Ring` + `collections.bitset.BitSet`),
shortest-path algorithms (`Path`), DAG topological sorting, connected and
strongly connected components (iterative Tarjan SCC), and Hopcroft-Karp
bipartite matching.

## Error Codes (`232000..232499`)

| Constant | Code | Category | Trigger |
| --- | --- | --- | --- |
| `err_invalid_policy` | `232001` | `invalid_input` | `.unset` policy enum or non-positive capacity/limits |
| `err_uninitialized` | `232002` | `invalid_input` | Zero-value or destroyed builder, graph, reverse index, frontier, path, or result |
| `err_invalid_node` | `232003` | `invalid_input` | Invalid or out-of-range node index or zero `NodeId{}` |
| `err_cross_graph_node` | `232004` | `conflict` | `NodeId` or `ReverseIndex` belonging to a different `CsrGraph` instance |
| `err_invalid_edge` | `232005` | `invalid_input` | Out-of-range endpoint in `add_edge` |
| `err_duplicate_edge` | `232006` | `conflict` | Duplicate edge under `DuplicateEdgePolicy.reject` |
| `err_self_loop_denied` | `232007` | `invalid_input` | Self-loop `(u, u)` under `SelfLoopPolicy.reject` |
| `err_negative_weight` | `232008` | `invalid_input` | Negative weight under `.non_negative_only`, `.dijkstra`, `.zero_one_bfs`, or `.dial_buckets` |
| `err_negative_cycle` | `232009` | `conflict` | Source-reachable negative-weight cycle detected by Bellman-Ford |
| `err_cycle_detected` | `232010` | `conflict` | Cycle encountered in `topological_sort` or `.dag_dp` |
| `err_directed_required` | `232011` | `invalid_input` | Directed-only operation (`topological_sort`, `.dag_dp`, `.strongly_connected`) invoked on an undirected graph |
| `err_not_bipartite` | `232012` | `conflict` | Odd cycle or self-loop detected during `bipartite_matching` |
| `err_unreachable` | `232013` | `not_found` | Calling `total_cost()` on an unreachable `Path` |
| `err_limit_exceeded` | `232014` | `limit_exceeded` | Builder `max_edges`, `Frontier` capacity, `max_relaxations`, `max_dial_bucket_weight`, or `resources.Budget` exceeded |
| `err_overflow` | `232015` | `invalid_input` | Checked integer/size overflow (including defence-in-depth integer distance guard at exact `f64` ceiling `2^53`) |
| `err_canceled` | `232016` | `canceled` | Cooperative `bctx.Context` canceled |
| `err_deadline_exceeded` | `232017` | `timeout` | Cooperative `bctx.Context` deadline exceeded |
| `err_nan_or_inf` | `232018` | `invalid_input` | Non-finite edge weight under `.reject`, `.zero_one_bfs`, or `.dial_buckets` |
| `err_allocation_failed` | `232019` | `unavailable` | Backing allocation failed |
| `err_undirected_required` | `232020` | `invalid_input` | Undirected-only operation (`bipartite_matching`) invoked on a directed graph |
| `err_invalid_weight` | `232021` | `invalid_input` | Non-integer or out-of-range edge weight in `.zero_one_bfs` (`> 1`) or `.dial_buckets` (`> max_weight`) |

## Public Types and Policies

- **`max_dial_bucket_weight`**: explicit hard ceiling (`65536`) on Dial's
  `max_weight` (`W`, allocating `W + 1` circular buckets).
- **`Directedness`**: `.unset`, `.directed`, `.undirected`.
- **`DuplicateEdgePolicy`**: `.unset`, `.reject`, `.keep_min_weight`,
  `.allow_parallel`.
- **`SelfLoopPolicy`**: `.unset`, `.reject`, `.allow`.
- **`WeightPolicy`**: `.unset`, `.non_negative_only`, `.allow_negative`.
- **`ShortestPathAlgorithm`**: `.unset`, `.bfs_unweighted`, `.dijkstra`,
  `.bellman_ford`, `.dag_dp`, `.zero_one_bfs`, `.dial_buckets`,
  `.bfs_direction_optimizing`.
- **`ComponentKind`**: `.unset`, `.connected`, `.weakly_connected`,
  `.strongly_connected`.
- **`NodeId`**: opaque stack handle carrying `{ graph_id u64, idx int }` with
  `is_valid() bool`, `index() int`, `graph_id() u64`, `equals(other) bool`.
- **`Edge`**: `{ src int, dst int, weight f64, label u32 }`.
- **`Topology`**: immutable value snapshot of graph identity, version,
  directedness, `node_count`, `edge_count`, `is_dag`, `component_count`,
  `has_negative_weights`, and `has_self_loops`.
- **`FrontierPushOutcome`**: `.unset`, `.enqueued`, `.already_present`, `.full`.
- **`Frontier`**: bounded FIFO working set backed by `collections.queue.Ring[int]`
  and `collections.bitset.BitSet` for O(1) membership tracking with strictly
  bounded memory (`new_frontier(max_nodes, capacity) !`, `push`,
  `try_push(idx) !FrontierPushOutcome`, `pop`, `contains`, `len`, `cap`,
  `clear`, `destroy`).
- **`BfsDirectionConfig`**: `{ alpha int, beta int, max_relaxations resources.Limit }`
  (`validate() !`, `strict_direction_optimizing_bfs_config()` with `alpha = 14`,
  `beta = 24`, unlimited inspections): explicit Beamer direction-optimizing BFS
  switching thresholds and edge-inspection budget.
- **`BfsReport`**: `{ reached_count int, inspected_edges u64, top_down_levels int, bottom_up_levels int }`:
  pure-value traversal summary.
- **`ReverseIndex`**: single-owner incoming-adjacency CSR index bound to a
  specific `CsrGraph` (`graph_id`, `version`), with `is_valid()`, `graph_id()`,
  `version()`, `node_count()`, `in_degree(node) !int`, and idempotent `destroy()`.
- **`ShortestPathConfig`**: `{ algorithm ShortestPathAlgorithm, max_relaxations resources.Limit, max_weight ?int, bfs_alpha ?int, bfs_beta ?int }`
  (`validate() !` rejects `.unset` algorithm, `.unset` limit, missing/negative/over-cap
  `max_weight` on `.dial_buckets`, missing/non-positive `bfs_alpha`/`bfs_beta`
  on `.bfs_direction_optimizing`, and algorithm-specific parameters on other
  algorithms). Presets: `strict_dijkstra_config()`, `strict_bellman_ford_config()`,
  `strict_dag_dp_config()`, `strict_bfs_config()`, `strict_zero_one_bfs_config()`,
  `strict_dial_config(max_weight int) !`, `strict_bfs_direction_optimizing_config()`,
  and `strict_bfs_direction_optimizing_config_with(alpha, beta, max_relaxations) !`.
- **`Path`**: owning shortest-path result (`is_valid()`, `is_reachable()`,
  `len()`, `node_at(i) !NodeId`, `copy_nodes_into(mut dst) !int`,
  `total_cost() !f64`, `algorithm()`, `relaxed_edges()`, `destroy()`).
- **`TopoOrder`**, **`Components`**, **`Matching`** (`partner_of(node) !(NodeId, bool)`,
  `is_matched(node) !bool`): single-owner result containers with idempotent `destroy()`.

## Operations

- **`GraphBuilder`**: `new_graph_builder(cfg) !`, `new_graph_builder_with_budget(cfg, mut budget) !`,
  `add_edge(src, dst, weight) !`, `add_labeled_edge(edge) !`, `build() !CsrGraph`
  (issues a fresh monotonic `graph_id` on every build; supports 0-edge graphs without
  allocating arc buffers), `destroy()`.
- **`CsrGraph`**: `node(index) !NodeId`, `node_count()`, `edge_count()`,
  `out_degree(node) !int`, `copy_neighbors_into(mut dst, node) !int`,
  `has_edge(src, dst) !bool`, `analyze_topology(ctx) !Topology`,
  `build_reverse_index(ctx) !ReverseIndex`,
  `bfs_distances_into(ctx, source, mut frontier, mut dst) !int`,
  `bfs_distances_into_with_scratch(ctx, source, mut frontier, mut scratch, mut dst) !int`
  (zero heap allocations on valid succeeding calls; error returns allocate `IError`; rejects overlapping `scratch`/`dst` with `err_invalid_policy`; error-atomic on `dst`; clears `frontier` on every traversal error exit),
  `bfs_distances_in_place(ctx, source, mut frontier, mut dst) !int`
  (zero heap allocations on valid succeeding calls; error returns allocate `IError`; explicitly non-atomic on `dst` once validation succeeds; private scratch buffers only; clears `frontier` on every traversal error exit),
  `bfs_distances_direction_optimizing_into(ctx, source, mut dst, cfg) !BfsReport`,
  `bfs_distances_direction_optimizing_with_reverse_into(ctx, source, rev, mut dst, cfg) !BfsReport`,
  `shortest_path(ctx, source, target, cfg) !Path`,
  `shortest_path_with_reverse(ctx, source, target, rev, cfg) !Path`
  (Bellman-Ford rejects only source-reachable negative cycles and uses warm-started
  exact two-tier Shewchuk repair within the shared `max_relaxations` budget whenever
  floating-point rounding produces an exact path improvement, returning correctly
  rounded IEEE-754 path costs; `.zero_one_bfs`
  runs in $O(V + E)$ with a fixed preallocated circular deque of capacity $2V$
  for finite integer weights in $\{0, 1\}$; `.dial_buckets` runs in worst-case
  $O(E + V \cdot (W + 1))$ time — classically $O(E + V \cdot W)$ for $W \ge 1$
  — and $O(V + W)$ space using $W + 1$ intrusive circular doubly-linked buckets
  for finite integer weights in $[0, W]$ with
  $0 \le W \le \text{max\_dial\_bucket\_weight}$, with defence-in-depth checked
  distance addition bounded by $2^{53}$; `.bfs_direction_optimizing` switches
  top-down $\leftrightarrow$ bottom-up using overflow-free Beamer rules
  $m_f > m_u / \alpha$ on strictly growing frontiers and $n_f \cdot \beta < n$
  on non-growing frontiers, reusing forward CSR on undirected graphs, lazily
  allocating bitmaps and directed reverse CSR only when bottom-up triggers,
  probing `target` first in bottom-up mode, selecting minimum-index incoming
  predecessors deterministically, and strictly enforcing `max_relaxations`
  across traversal edge inspections in both directions — excluding optional
  one-time $O(V + E)$ lazy reverse-index construction on directed graphs without
  a pre-built `ReverseIndex`),
  `topological_sort(ctx) !TopoOrder`,
  `components(ctx, kind) !Components`,
  `bipartite_matching(ctx) !Matching` (requires `.undirected`, failing closed
  with `err_undirected_required` on directed graphs), `destroy()`.
