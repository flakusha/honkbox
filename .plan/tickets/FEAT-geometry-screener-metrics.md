<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Geometry screener metrics as a pure module

<!-- markdownlint-disable MD013 MD034 -->

Status: done (module + tests landed; GLB route wiring landed 2026-12-19 — `geometry_screener::screen` is called from the blender ingest seam via the bounded geometry decoder; ASCII-PLY decode remains future work)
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
- Wired (2026-12-19, this worktree): the bounded GLB geometry decoder
  `crates/server/src/model_formats/geometry.rs` (`screen_glb`) reads the POSITION (vec3 f32)
  and triangle-index accessors out of the already-validated BIN chunk — every offset, stride,
  count and span checked against the bufferView/BIN lengths and the container budgets BEFORE
  any slice or allocation — and calls `geometry_screener::screen`; the hand-off is
  `crates/server/src/model_formats/glb.rs:64-68` (after `validate_gltf_document`), carried on
  `ValidatedModel.geometry: Option<serde_json::Value>`
  (`crates/server/src/model_formats/common.rs:84-90`) and persisted by
  `validation_sidecar` (`common.rs:326-337`) as a `geometry_screening` section. The sidecar
  reader in the wire tests reads the rejection codes back
  (`crates/server/tests/geometry_screen_wire.rs:296-300, 318-322`), so the vocabulary is live
  under `clippy -D warnings`. Honest notes: ASCII-PLY decode is NOT part of this slice (GLB
  only, per the slice brief); a GLB with no decodable triangle mesh records NO
  `geometry_screening` section (`Ok(None)`) rather than a fake pass; screening rejections are
  measurements only and never reject the request (no threshold, no 400-on-rejection); the
  route call site (`routes/blender.rs::validate_input_artifact`) is UNCHANGED because the
  section flows through `ValidatedModel` into the sidecar that path already writes; the
  screener is included RELATIVELY inside `model_formats/geometry.rs` so the ~80 `#[path]`
  test harnesses that compile `model_formats` standalone still build, and the
  `#[allow(dead_code)]` at `main.rs:15-17` is removed (production caller exists).
  Gates (CARGO_TARGET_DIR=/tmp/honkbox/cargo, --locked, serial): `cargo test -p
  honkbox-server --bin honkbox model_formats` 0 (74 passed incl. 9 new decoder unit tests),
  `--bin honkbox geometry_screener` 0, `--test geometry_screener` 0, `--test model_formats` 0,
  `--test geometry_screen_wire` 0 (691 passed incl. 2 new route tests), `cargo fmt --all --
  --check` 0, `cargo clippy -p honkbox-server --bin honkbox -- -D warnings` 0;
  `cargo clippy -p honkbox-server --all-targets -- -D warnings` 101 with the ONLY
  findings in the sibling lane's reserved files (`tests/bootstrap_plans.rs` E0603/E0062
  against `src/downloads/bootstrap.rs`; `tests/policy_decisions.rs:562` extension comparison) —
- Follow-ups from final review (2026-12-20, same worktree): (1) `triangle_primitive`
  (`model_formats/geometry.rs:198-227`) now also requires a PRESENT indices accessor to be
  non-sparse/non-normalized before the primitive is declared readable, so `decoded: true`
  never overstates what was read (sparse indices → `Ok(None)`); new unit test
  `a_sparse_index_accessor_decodes_nothing`; the out-of-range indices-reference test became
  `an_out_of_range_index_accessor_reference_decodes_nothing` (honest skip, per the same rule).
  (2) `accessor_span`'s misleading `start` variable (it held the span END) renamed to `end`
  with a clarifying comment (:282-295). Gates re-run: `cargo test --locked -p honkbox-server
  --bin honkbox model_formats` 0 (75 passed, incl. 10 geometry decoder unit tests),
  `--test geometry_screen_wire` 0 (692 passed), `--test model_formats` 0,
  `cargo clippy -p honkbox-server --all-targets -- -D warnings` 0 (clean, including the
  sibling lanes' targets after their compile-fix landed), `cargo fmt --all -- --check` 0.
  One environmental note: the first bin-test reruns hit E0063 `EngineBundleManifest` missing
  fields from a concurrent lane's mid-edit state poaching the shared target dir; a scoped
  `cargo clean -p honkbox-server -p honkbox-api-types` cleared it and the gate went green.
  No cargo gate run in this reconciliation lane. Codegen wave gates: `rustfmt --edition 2024 --check
  crates/server/src/main.rs crates/server/src/geometry_screener.rs` exit 0; `CARGO_TARGET_DIR=/tmp/cargo-honkbox
  cargo check --locked -p honkbox-server --no-default-features --all-targets` exit 0 (0 errors, 29 pre-existing
  dependency warnings, no diagnostics mentioning `geometry_screener` or `main.rs`).
- PLY decode follow-up (2026-12-20, branch `feat/wave15-ply-geometry-2026-12-20`, stacked on
  `feat/wave14-2026-12-19`): PLY meshes are now screened through `geometry_screener::screen`
  by a new three-module slice — `crates/server/src/model_formats/ply_geometry.rs` (facade:
  `screen_ply` (:32) + the same `record()` section shape as the GLB lane (:61-95),
  `ply_elements.rs` (header re-walk for property NAMES/types + vertex/face role match),
  `ply_payload.rs` (bounded `ascii` and `binary_little_endian` payload decode: x/y/z
  float/double vertex properties + one integer-typed face list of corner indices; caps
  from the ply registry `entries`/`uncompressed_bytes` budgets via `ContainerLimits`,
  list-length and byte-span bounds checked BEFORE any slice or allocation; unsupported
  layouts → honest `Ok(None)`; malformed payload → the existing `Truncated`/`HeaderInvalid`
  vocabulary, never a panic). Hand-off is ONE call in `ply.rs::validate_ply` after the
  existing header/size gate (ply.rs:82-89) flowing through
  `ValidatedModel.geometry` → `validation_sidecar` (common.rs:301-306, unchanged shape);
  no `geometry.rs`/`glb*`/`geometry_screener.rs`/`routes/**` edit and no private helper of
  `geometry.rs` was needed. Unit tests: 6 in `ply_geometry.rs` (good tetra ASCII + binary
  LE, truncated ASCII + binary payloads, face list length > cap → `TooLarge`, colors-only
  unknown layout → `None`). Route tests: 2 in `tests/geometry_screen_wire.rs` mirroring the
  GLB pair (`sidecar_carries_geometry_screening_for_a_screened_ply`,
  `degenerate_ply_records_rejections_and_is_still_accepted`).
  GATES NOT RUN (operator hold, 2026-12-20): no box above is ticked on the strength of this
  slice. Pre-hold partial evidence only: `cargo test --locked -p honkbox-server --bin
  honkbox model_formats` EXIT 0 (on the pre-split single-file version of the decoder, before
  the ply_geometry/ply_elements/ply_payload split — the split itself is UNVERIFIED),
  `cargo fmt --all` EXIT 0 (formatting only). Owed gates: the same bin test on the split,
  `cargo test --locked -p honkbox-server --test geometry_screen_wire`,
  `--test geometry_screener`, `cargo clippy --locked -p honkbox-server --all-targets --
  -D warnings`, `cargo fmt --all -- --check`, `bun run plan:index:validate`.

### CORRECTION 2026-12-20 (land job `w15-land`): gates RUN and GREEN — the "GATES NOT RUN" statement above is superseded

Context: branch re-anchored onto the landed PLY reader/writer by merging
`feat/wave15-ply-2026-12-20` (tip `7f46c4a9`, = master `fb20b321` + wave15 PLY
commits) into this branch; merge commit `097a5c6d` (conflict resolutions:
`ply.rs` takes A's bounded reader/writer and appends `screen_ply` after the
bounded decode, `validate_ply` widened to return
`(Option<u32>, Option<serde_json::Value>)`; `downloads/bootstrap.rs` takes the
master/A side of the `ERROR_CODE_MIXED_REQUEST` doc dedup;
`TASK-safety-audit-trail.md` keeps this branch's richer verified status).
Branch remains stacked on `feat/wave14-2026-12-19` @ `8008bbdf` + wave14's
other commits + A; NOT merged to master.

| Gate (all `--locked`, `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, tip `01733cf7`) | Exit | Result |
|---|---|---|
| `cargo test -p honkbox-server --test model_formats` | 0 | all passed |
| `cargo test -p honkbox-server --bin honkbox model_formats` | 0 | all passed (incl. `model_formats::ply::tests`) |
| `cargo test -p honkbox-server --test geometry_screen_wire` | 0 | both wire tests pass |
| `cargo test -p honkbox-server --test geometry_screener` | 0 | untouched module stays green |
| `cargo clippy -p honkbox-server --all-targets -- -D warnings` | 0 | clean after `01733cf7` |
| `cargo fmt --all -- --check` | 0 | clean |
| `bun run plan:index:validate` | 0 | valid |

Fixes committed for the green run (`01733cf7`):
- `ply_payload.rs` — doc backticks, `malformed(&str)`, `ScreenedMesh` type
  alias (type_complexity x2), `u8::is_ascii_whitespace` method paths,
  face-list skip's `Result` deliberately dropped (`let _`; exhaustion is
  caught by the next row's read).
- `ply_geometry.rs` — `#[allow(clippy::duplicate_mod)]` on the relative
  `geometry_screener.rs` include: the same file is intentionally loaded under
  two module paths (here and in `geometry.rs`, which this lane must not
  modify).
- `tests/geometry_screen_wire.rs:349` — `ToString` method path.

The six unit tests and two wire tests named above are all green on the
re-anchored tree; the pre-hold "split UNVERIFIED" caveat is closed.
