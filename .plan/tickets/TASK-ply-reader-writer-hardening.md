<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Wrap `ply-rs` behind the `model_formats` vocabulary with bounds

<!-- markdownlint-disable MD013 MD034 -->

<!-- NOTE 2026-12-20 (docs lane `docs/plan-ply-ticket-2026-12-20`): the title and the Context/Change
     sections below still describe wrapping `ply-rs`; they are kept verbatim for issue-binding
     stability. The recorded decision supersedes them: the landed reader/writer is NATIVE (no new
     dependency; `cargo tree` shows no `ply-rs`), per the DECISION 2026-12-20 entry below and the
     CORRECTION 2026-12-20 in Verified. The `ply-rs` wrapper implementation on lane
     `lane/wave16-2026-12-20` (wave16 commit `9303546c`) is superseded by the native implementation
     and must NOT land. -->

Status: done
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: PLY reading and writing go through the `model_formats` vocabulary with element-count and list-property bounds, `binary_big_endian` is rejected by name, and the writer's bytes are golden-diffed.
Verification: `cargo test --locked -p honkbox-server --bin honkbox model_formats`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (PLY section, step 3), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C32), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§2 area-A gap: no native mesh decoder), `.plan/tickets/TASK-model-format-validation.md` (done — header gates only)
Resources: small PLY fixtures (ASCII, binary little-endian, binary big-endian, oversized list property); no external tools

## Context

`[FACT]` `TASK-model-format-validation.md` landed PLY **header** gates; there is no native PLY reader in honkbox.
`[INFERENCE]` `ply-rs` is the smallest credible dependency; whether it is already in the lockfile must be
confirmed with `cargo tree` before this ticket is started.

## Change

- Wrap `ply-rs` behind the `model_formats` vocabulary so PLY errors become named rejections.
- Bound element counts and list-property payload sizes; an oversized file is rejected before allocation.
- Reject `binary_big_endian` **naming the encoding** rather than failing generically.
- Golden-diff the writer's output bytes.

## Acceptance criteria

- [x] PLY read and write go through the `model_formats` vocabulary and produce named rejections.
- [x] An oversized element count or list property is rejected before allocation, with a named code.
- [x] `binary_big_endian` is rejected with the encoding named in the error.
- [x] The writer's bytes are golden-diffed against a committed fixture.
- [x] No new dependency beyond `ply-rs` (confirmed by `cargo tree`).

## Non-goals

- No PLY→GLB conversion pipeline, no point-cloud/LAS work, no geometry repair.

- Claimed 2026-12-19 by lane `wave14-2026-12-19`; Status stays `proposed` until code lands (`LANE-wave14-2026-12-19.md`).

- DECISION 2026-12-20 (lane `wave15/l1-ply`, director call): the "confirm `cargo tree` / maybe add
  `ply-rs`" question is resolved AGAINST the dependency — the NATIVE reader is extended instead;
  `ply-rs` is absent from `Cargo.lock` (re-verified in research 2026-12-19) and stays absent.
  `Cargo.toml`/`Cargo.lock` untouched.

## Verified (append-only)

- Implemented 2026-12-20 on `feat/wave15-ply-2026-12-20` (worktree `tree/feat-wave15-ply-2026-12-20`,
  cut from master): bounded PLY payload decode (`ply_reader.rs`), canonical little-endian binary
  writer (`ply_writer.rs`), header grammar with property capture (`ply_header.rs`), gate wiring
  (`ply.rs`, `model_formats.rs`), golden fixture
  `crates/server/tests/fixtures/model_formats/ply.writer.golden`, unit + integration tests
  (ASCII round trip, binary LE round trip, truncated payload, list-length overflow binary + ASCII,
  big-endian named reject, golden byte equality). No new reject variant needed — existing
  `HeaderInvalid`/`Truncated`/`TooLarge` cover every new case.
- GATES NOT RUN (operator hold, 2026-12-20). Status: **in-progress**. Unrun gates owed:
  `cargo test --locked -p honkbox-server --bin honkbox model_formats`,
  `cargo test --locked -p honkbox-server --test model_formats`,
  `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`,
  `cargo fmt --all -- --check`, `bun run plan:index:validate`.
- Pre-hold evidence (from the gates that DID run before the hold): pre-existing master compile
  break at the base blocks bin-target gates: `error[E0063]: missing fields animation_readiness,
  lod_set, origin and 3 other fields in initializer of honkbox_api_types::EngineBundleManifest`
  at `crates/server/src/engine_bundle.rs:357`. `cargo test --test model_formats` reached 104
  passed / 4 failed on the pre-fix revision; all four failures were test-expectation fixes in my
  own new tests (round-trip schema canonization, ASCII truncation path, exact-token payload for a
  pre-existing tab-header test) — fixed on disk, NOT re-verified by a gate.
- No acceptance box is ticked: every box needs a green gate that has not run.

### CORRECTION 2026-12-20 (land job `w15-land`): gates RUN and GREEN — the "GATES NOT RUN" statement above is superseded

| Gate (all `--locked`, `CARGO_TARGET_DIR=/tmp/honkbox/cargo`) | Exit | Result |
|---|---|---|
| `cargo test -p honkbox-server --test model_formats` | 0 | all passed, 0 failed |
| `cargo test -p honkbox-server --bin honkbox model_formats` | 0 | 108 passed, 0 failed (incl. all `model_formats::ply::tests`) |
| `cargo clippy -p honkbox-server --all-targets -- -D warnings` | 0 | clean |
| `cargo fmt --all -- --check` | 0 | clean |
| `bun run plan:index:validate` | 0 | valid |
| `cargo tree -p honkbox-server` (ply-rs absence) | — | 0 matches for `ply-rs` |

Fixes committed for the green run:
- `ply_writer.rs:87` — `#[allow(clippy::cast_possible_trunc)]` is a nonexistent lint name (`unknown_lints` is denied); corrected to `cast_possible_truncation`.
- `ply.rs:141` — inner test import `crate::model_formats::common::…` only resolved in the `tests/model_formats.rs` harness mount and broke every other integration-test mount (`E0432`); now `super::super::common::PLY_MAX_ELEMENTS` (mount-independent).
- `ply.rs:68` — `decode_validated` was dead in lib/bin targets (clippy `-D warnings`); `validate_ply` now calls it directly as the single shared bounded-decode path (header re-parsed; documented).
- `ply_writer.rs:76/79` — reviewer-predicted `usize::from(count)` does not compile (`usize: From<u32>` absent in std); the on-disk `count as usize` (lossless on 64-bit, lint-free) restored.

Status: done — all five acceptance boxes are gate-backed.

Status: done (2026-12-20: aligned with the header; the correction above supersedes the earlier in-progress note).
