<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Typed OpenSCAD job route

**Status:** in progress
**Priority:** high
**Effort:** Medium
**Epic:** epic-external-tools
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Acceptance: POST /v1/jobs/openscad accepts a content-addressed SCAD artifact id, a bounded name/value variable map, a pinned engine contract, and one bounded output format; runs through the existing jobs/events lifecycle and supervised process group; publishes output.stl plus a path-free manifest only after durable artifact/status commit. No filesystem path, raw argv, include/library passthrough, network, generic exec, automatic install, or new Rust dependency. Missing OpenSCAD is a named 501; invalid source/params/version/output bounds are rejected before admission; cancel/timeout kills the process group and releases the lease. First slice: OpenSCAD to STL for loop-lore Blender import; OFF/SVG/3MF and CadQuery/Inkscape remain explicit non-goals. Research: ../loop-lore/.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md (H-DCC1/H-DCC2).

**Context:**

loop-lore owns chat/persona/chat-context authoring; honkbox owns bounded execution, process supervision, artifact publication, and engine capability truth. Reuse the Blender job lifecycle and external-tool probes; do not build a general shell endpoint or a CAD feature graph in this slice.

**Acceptance Criteria:**

- [ ] Typed request accepts only a 64-hex SCAD artifact id, a bounded deterministic variable map, an OpenSCAD version contract, and `{format: "stl", maxBytes}`; no path, raw argv, includes, libraries, or network controls.
- [x] Request/source/variable/version/output validation happens before job admission; absent OpenSCAD returns a named 501 without registering a job.
- [x] The run uses the existing supervised process group and job lease; cancel/timeout kills the group, writes explicit terminal status, and releases the lease.
- [x] Success publishes `output.stl` and a path-free manifest after durable `.part`/fsync/rename commits; failure never promotes partial STL output.
- [x] API/OpenAPI and tests cover success, missing tool, invalid input, output bound, cancel/timeout, and manifest publication ordering.

## Verified (w17-ticket-closeout-docs, 2026-12-20 — re-read on branch `wave17-2026-12-20`, base master `ca4a52b0d`)

Citation corrections (dated, no silent rewrite):

- `routes.rs:241` (wiring) is stale: the openscad module now lives at `crates/server/src/routes.rs:150-153` (`#[path = "routes/openscad.rs"] pub(super) mod openscad;` plus `routes/openscad_exec.rs`), with the utoipa path import at `crates/server/src/routes.rs:202`.
- `routes/openscad.rs:202-361` (route region) shifted: the `#[utoipa::path]` annotation and `post_openscad_job` now span `crates/server/src/routes/openscad.rs:202-293`, with `engine_gate` at `:344-365` and `plan_job` at `:371-435` (file is 446 lines).
- The other citations verified as cited: `salvo_routes/generation.rs:46` (`/v1/jobs/openscad` mount), `routes/openapi.rs:111` (`post_openscad_job` in the OpenAPI document), `metrics.rs:116` (`"/v1/jobs/openscad"` path vocabulary) and `metrics.rs:226` (`"openscad"` job-kind vocabulary), `tests/openscad_jobs.rs:398` (OpenAPI path assertion), `tests/capabilities.rs:958-1033` (limits `:958-973`, probe agreement `:976-1016`, missing-tool 501 `:1031-1034`).

Per-box evidence:

- Box 2 — TICKED: admission order `crates/server/src/routes/openscad.rs:306` (`plan_job`) then `:307` (`engine_gate`), registration only at `:317-328` (`admit_then_register`; "a rejected request never enters the registry"); `plan_job` validates manifest version, prop dimensions/segments, `output.max_bytes` and `timeout_secs` before admission (`:371-435`); absent engine is a named 501 `openscad_unavailable` (`:344-353`); test `crates/server/tests/openscad_jobs.rs:492` (`a_missing_engine_is_a_named_501_without_a_job`) and version-mismatch 409 `:513`.
- Box 3 — TICKED: supervised run `crates/server/src/routes/openscad_exec.rs:130-145` (`supervisor::Spec` with `plan.timeout`, `spec.cancel` token, `spec.lease`; process-group teardown per the comment at `:142-144`); TimedOut/Cancelled outcomes `:201-202`; lease and guard released even when the spawn task cannot start (`:19-40`); explicit terminal records via `publish_terminal` (`:366-371`); the process-group-kill cancel checkpoint is exercised in `crates/server/tests/cancel_checkpoints.rs:147`.
- Box 4 — TICKED: `output.stl` constant (`openscad_exec.rs:64`) and path-free `manifest.json` written with `jobs::write_atomic`, published by one same-filesystem rename with directory fsync (`:263-296`); the `done` `status.json` is the commit marker and last write (`:297-298`); failures clear the bundle and leave only a terminal record (`:232-246`, `:366-371`); tests `crates/server/tests/openscad_jobs.rs:338` (success bundle + hash-checked manifest) and `:648` (failure leaves no artifact or manifest).
- Box 5 — TICKED: OpenAPI `crates/server/src/routes/openapi.rs:111`; success `crates/server/tests/openscad_jobs.rs:338,403`; missing tool `:492`; invalid input including the output bound and timeout bound `:431` and `:453-458`; cancel/timeout kill `crates/server/tests/cancel_checkpoints.rs:147`; publication ordering (manifest before `done`) asserted in `:338-400`; advertised-limits honesty `crates/server/tests/capabilities.rs:958-973`.

Box 1 stays UNTICKED — contract mismatch, needs a scope decision rather than a tick: the landed request is a closed typed prop, not artifact-id + variable map. `crates/api-types/src/api/jobs_3d.rs:278-297` defines `OpenScadProp` (`Box{width_mm,depth_mm,height_mm}` / `Cylinder{diameter_mm,height_mm,segments}`) and `:303-316` defines `OpenScadJobRequest` (`manifest`, `prop`, `engine.openscad_version`, `output.max_bytes`, `timeout_secs`); the recipe is generated server-side from the two validated shapes only (`openscad_exec.rs:212-228`). There is no 64-hex SCAD artifact id, no caller variable map, and no `{format}` field (STL is fixed as v1's only output, `jobs_3d.rs:310`). The no-path / no-argv / no-includes / no-network half holds by construction (`jobs_3d.rs:273-275` docs plus `deny_unknown_fields` at `:277,302`). Owed: either rewrite box 1 to the landed typed-prop contract or file the variable-map slice as a follow-up ticket.

Status stays `in progress` solely because box 1 is an open contract-shape decision and the box-5 tests were verified by code read only — `cargo test --locked -p honkbox-server --test openscad_jobs` is on operator hold and has not been rerun on this branch.

## Verified (w17 finalizer, 2026-12-20)

- `cargo test --locked -p honkbox-server --test openscad_jobs` PASS (exit 0,
  worktree `tree/wave17-2026-12-20`): box 5's named gate has now run green on
  this branch, so the box-5 assertions are no longer code-read-only.
- Status stays `in progress` solely because box 1 remains an open
  contract-shape decision.
