<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Wire the landed `model_formats` gate into one real route

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-17; wired into POST /v1/jobs/blender and landed as 1858c18a..e1312f2c; scoped cargo gates recorded below; `bun run test:server` not run)
Priority: P1
Epic: epic-binary-formats
Owner: unassigned
Acceptance: one named route calls the already-landed `model_formats` validator, answers a named `ModelReject` code before any subprocess starts, and writes a validation sidecar — so the module stops being dead code.
Verification: `cargo test --locked -p honkbox-server --bin honkbox model_formats`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T1), `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (step 0), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C19), `crates/server/src/model_formats.rs:74,100,111`, `.plan/tickets/TASK-model-format-validation.md` (done — the gate itself)
Resources: per-test model dirs with one valid and one truncated fixture per registry row; no external tools

## Context

`[FACT]` `model_formats.rs:74` says "Wiring point (no route consumes the gate yet)", `:100` carries
`#![allow(dead_code)]` and `:111` repeats "The gate has no in-crate consumer yet".
`[FACT]` `TASK-model-format-validation.md` is **done** — it landed the gate. This ticket wires it; it does not
re-implement it.

## Change

- Pick one named route (model-artifact ingest **or** engine-bundle export) and call `validate_model` there.
- A rejected artifact answers with a named `ModelReject` code **before** any subprocess starts.
- Write a `<artifact>.validation.json` sidecar next to the artifact.
- Remove or narrow the `#![allow(dead_code)]` at `model_formats.rs:100`.

## Acceptance criteria

- [x] Exactly one named route calls `model_formats::validate_model`, asserted by a test.
- [x] A rejected artifact answers with a named `ModelReject` code before any subprocess starts.
- [x] A `<artifact>.validation.json` sidecar is written for an accepted artifact.
- [x] `model_formats.rs:100`'s `#![allow(dead_code)]` is removed or narrowed to the still-unused items.
- [x] One valid and one truncated fixture per registry row.

## Non-goals

- No native accessor parsing (that is `FEAT-glb-native-reader-accessor-validator`), no new format, no decoder
  dependency without `deny.toml` approval.

## Verification

Wired into `POST /v1/jobs/blender` (`crates/server/src/routes/blender.rs`): the only route that already resolves a stored model artifact into a plannable mesh before any engine check, with an existing `{error:{code,message}}` envelope and no DTO change.

- `cargo fmt --all -- --check` — exit 0
- `cargo check --locked -p honkbox-server` — exit 0
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` — exit 0 (only pre-existing build-script/dependency warnings; no new dead-code finding)
- `cargo test --locked -p honkbox-server --bin honkbox model_formats` — exit 0 (65 passed, 666 filtered out)
- `cargo test --locked -p honkbox-server --test blender_jobs` — exit 0 (650 passed, 1 ignored)
- `cargo test --locked -p honkbox-server --test model_formats` — exit 0 (100 passed)
- `cargo test --locked -p honkbox-server --bin honkbox` — exit 0 (726 passed, 5 ignored)
- `bun run codegen:check` — exit 0 (55 api-types tests passed; no drift in `packages/web-ui/src/gen/`)
- Remaining unrun verification: `bun run test:server` (ticket Verification field). `bun run deny` is not named in this ticket.
- Landed on master as `1858c18a`, `629e30d8`, `b939071a`, `78c19d50`, `e1312f2c`; wiring verified at `crates/server/src/routes/blender.rs:377` (`spawn_blocking`), `:665` (`validate_model`) and `:682` (sidecar), with the validator exported at `crates/server/src/model_formats.rs:112`.
