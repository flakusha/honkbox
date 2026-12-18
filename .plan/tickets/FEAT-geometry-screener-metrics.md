<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Geometry screener metrics as a pure module

<!-- markdownlint-disable MD013 MD034 -->

Status: done (module + tests landed; route wiring NOT landed — `geometry_screener::screen` has no production caller and still needs decoded geometry)
Priority: P1
Epic: epic-binary-formats
Owner: unassigned
Acceptance: a pure, unit-tested module reports named geometry metrics (bounding box, NaN/Inf, index range, edge incidence) and turns each violation into a named rejection — with no threshold asserted before a corpus exists.
Verification: `cargo test --locked -p honkbox-server --bin honkbox screener`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-processing-sidecar-to-rust-2026-12-13.md` (§7 matrix, §8 step 1), `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (row 2), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C21), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 9: no screener in honkbox; nearest is loop-lore's `TASK-mesh-qa-and-repair-chain`)
Resources: `docs/decisions/geometry-screener-metrics.md` (the metric-definition note), tiny in-memory meshes; no external tools, no corpus

## Context

`[FACT]` No geometry screener exists in honkbox; the nearest neighbour is a loop-lore ticket in another repo.
`[INFERENCE]` Metric **definitions** are contract work that can land now; metric **thresholds** need a local
corpus that does not exist (`TASK-fixture-license-allowlist` and the deferred corpus ticket are the blockers).

## Change

- A one-page note maps every metric to a stable name before code lands.
- A pure module computes bounding box, NaN/Inf presence, index range and edge incidence.
- Each violation is a named rejection, never a panic.
- The module is wired into the `FEAT-model-format-gate-wiring` seam. **[BLOCKED — needs decoded GLB/PLY geometry]**
  The seam exists and is wired (`POST /v1/jobs/blender` → `crates/server/src/routes/blender.rs:652-673`
  `validate_input_artifact` → `model_formats::validate_model`), but `model_formats` validates headers and accessor
  tables without decoding vertex positions or triangle indices (`crates/server/src/model_formats.rs:1-42`),
  while `geometry_screener::screen` requires decoded `positions`/`indices` (`crates/server/src/geometry_screener.rs:120`),
  so wiring still needs a GLB/PLY geometry decoder (`.plan/tickets/FEAT-glb-native-reader-accessor-validator.md`
  validates accessor tables but decodes no vertices). `geometry_screener` has no production caller.
  Both wiring options were evaluated and fail as-is: metrics-only in the sidecar leaves `GeometryScreening.rejections` dead
  under `clippy -D warnings`; rejections-as-route-400 would assert a pass/fail verdict the ticket's non-goals forbid before a
  corpus exists.

## Acceptance criteria

- [x] A one-page note maps every metric to a name, and the module's names match it exactly.
- [x] The module is pure and unit-tested for bounding box, NaN/Inf, index range and edge incidence.
- [x] Each violation produces a named rejection; no input panics.
- [x] The metric-definition note (listed under `## Resources`) names every metric the module exposes, and the module exposes no metric that the note does not name.

## Non-goals

- No winding repair, weld, degenerate/duplicate removal or booleans (G0–G5 algorithm work, blocked on a corpus), no
  decimation (`lod.rs:3`), no pass/fail verdict.
- The metric harness asserts no threshold: any bound must come from a corpus, and the ticket names the measurement instead of a number.

## Verified

- `crates/server/src/geometry_screener.rs` — pure module; own `GeometryReject` enum (codes `geometry_nan_coordinate`,
  `geometry_infinite_coordinate`, `geometry_index_out_of_range`, `geometry_dangling_index`, `geometry_degenerate_triangle`,
  `geometry_non_manifold_edge`); `model_formats::common::ModelReject` neither reused nor edited. Metrics:
  `bounding_box`, `nan_coordinate_count`, `infinite_coordinate_count`, `min_referenced_index`, `max_referenced_index`,
  `out_of_range_index_count`, `boundary_edge_count`, `manifold_edge_count`, `non_manifold_edge_count`,
  `degenerate_triangle_count` — the same ten, and no others, as `docs/decisions/geometry-screener-metrics.md`.
- `crates/server/tests/geometry_screener.rs` — `#[path = "../src/geometry_screener.rs"]` include (same pattern as
  `crates/server/tests/model_formats.rs`); covers empty mesh, bounding box, NaN/Inf, out-of-range index, degenerate
  triangle, boundary/manifold/non-manifold edge incidence, stable rejection codes, and hostile inputs that must not panic.
- `docs/decisions/geometry-screener-metrics.md` + one index row in `docs/README.md`.
- No threshold and no verdict is asserted anywhere; no corpus exists, so nothing is claimed about "good" geometry.
- No new dependency; `Cargo.toml`/`Cargo.lock` untouched; no api-types, `vendor/`, `downloads/`, `routes/` or
  `model_formats/` change.
- Verified (2026-12-18, this worktree): re-read `crates/server/src/geometry_screener.rs` (all six named
  rejection codes and exactly the ten metrics above), `crates/server/tests/geometry_screener.rs:9-12`
  (`#[path = "../src/geometry_screener.rs"]` include), and `docs/decisions/geometry-screener-metrics.md`.
  `geometry_screener` is still not wired: `crates/server/src/main.rs:15-17` now declares
  `mod geometry_screener;` behind a narrow `#[allow(dead_code)]` with a one-line blocker comment; the
  module is compiled into the bin but has NO production caller, and wiring remains blocked on the missing
  GLB/PLY geometry decoder (`model_formats::validate_model` as the intended seam).
  `crates/server/src/routes/blender.rs:652-673` calls only
  `model_formats::validate_model` (`FEAT-model-format-gate-wiring` is in-progress, not `proposed`).
  No cargo gate run in this reconciliation lane. Codegen wave gates: `rustfmt --edition 2024 --check
  crates/server/src/main.rs crates/server/src/geometry_screener.rs` exit 0; `CARGO_TARGET_DIR=/tmp/cargo-honkbox
  cargo check --locked -p honkbox-server --no-default-features --all-targets` exit 0 (0 errors, 29 pre-existing
  dependency warnings, no diagnostics mentioning `geometry_screener` or `main.rs`).
