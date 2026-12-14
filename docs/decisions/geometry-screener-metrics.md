<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip) -->

# Geometry screener metric definitions

Status: accepted (definitions only) · Epic: epic-binary-formats · Ticket: FEAT-geometry-screener-metrics

The screener **measures** geometry; it never judges it. No corpus of accepted
models exists yet, so this note fixes the *names* of the measurements and the
*names* of the rejection codes, and deliberately fixes no threshold and no
pass/fail verdict. Bounds arrive with the corpus, not before.

The module is `crates/server/src/geometry_screener.rs`; the field names below
are its `GeometryMetrics` fields, one for one.

## Metrics

| Metric name | Type | Definition |
| --- | --- | --- |
| `bounding_box` | `Option<BoundingBox>` | Axis-aligned bounds of the **finite** coordinates: `min` and `max` per axis. `None` when no coordinate is finite. |
| `nan_coordinate_count` | `usize` | Number of coordinate components that are NaN. |
| `infinite_coordinate_count` | `usize` | Number of coordinate components that are infinite (±∞). |
| `min_referenced_index` | `Option<u32>` | Smallest vertex index referenced by any triangle corner. |
| `max_referenced_index` | `Option<u32>` | Largest vertex index referenced by any triangle corner. |
| `out_of_range_index_count` | `usize` | Number of triangle corners whose vertex index is `>= vertex_count`. |
| `boundary_edge_count` | `usize` | Number of undirected edges incident to exactly one triangle. |
| `manifold_edge_count` | `usize` | Number of undirected edges incident to exactly two triangles. |
| `non_manifold_edge_count` | `usize` | Number of undirected edges incident to three or more triangles. |
| `degenerate_triangle_count` | `usize` | Number of triangles that repeat a vertex or enclose zero area. |

Two definitions need stating explicitly:

- An **edge** is an unordered vertex pair, counted once per triangle that
  contains it. Triangles with an out-of-range corner and degenerate triangles
  contribute no edges.
- **Zero area** means the cross product of the triangle's two edge vectors is
  the zero vector.

## Rejection codes

Each violation is one named code. The codes are owned by the module's own
`GeometryReject` enum — the model-format gate's `ModelReject` is not reused,
because these describe geometry rather than a file container.

| Code | Raised when |
| --- | --- |
| `geometry_nan_coordinate` | A coordinate component is NaN. |
| `geometry_infinite_coordinate` | A coordinate component is infinite. |
| `geometry_index_out_of_range` | A triangle corner references a vertex that does not exist. |
| `geometry_dangling_index` | The index list ends with one or two indices that form no triangle (they are dropped from edge counting). |
| `geometry_degenerate_triangle` | A triangle repeats a vertex or encloses zero area. |
| `geometry_non_manifold_edge` | An edge is shared by three or more triangles. |

## Scope

- Pure: no I/O, no globals, no input mutation. Any input — empty arrays,
  out-of-range indices, NaN/Inf, degenerate triangles — yields measurements
  and named rejections, never a panic.
- Not wired into the model-format gate; that is `FEAT-model-format-gate-wiring`.
  Until that lands the module is reachable only through the `#[path]` include
  in `crates/server/tests/geometry_screener.rs`.
- No winding repair, weld, decimation, booleans or removal work — those need
  the corpus.
