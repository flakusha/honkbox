<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Import a model file from a local path into the managed root

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: an admin-authorized import copies a local file into the managed root, hashes it with the existing bounded streamer, writes the artifact sidecar and records `user_supplied` provenance — never moving the user's file.
Verification: `cargo test --locked -p honkbox-server --bin honkbox models`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (G-8, §12 draft 8), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C08), `.plan/tickets/TASK-shared-model-library.md` (done — "user files never moved"), `crates/server/src/downloads/options.rs:171-187`, `TASK-model-provenance-contract.md`
Resources: per-test temp model roots and small fixture files; no network

## Context

`[FACT]` A user with a model on disk has no supported way to bring it into the managed root; the shared-library
ticket deliberately never moves user files. `[INFERENCE]` The import must therefore be a **copy**, with the
identity and provenance rules the provenance contract already defines (`user_supplied` by default).

## Change

- `POST /v1/models/import` (admin scope) copies a local file into an allowlisted managed subroot.
- Compute SHA-256 with the existing bounded-buffer streamer; write `<file>.sha256.json`.
- Record `user_supplied` provenance; never infer provider, revision or licence from the filename.
- An existing destination is never silently overwritten; the caller's file is never moved or deleted.

## Acceptance criteria

- [x] The route copies, hashes, writes the sidecar and records `user_supplied` provenance in one fixture (`import_copies_hashes_and_surfaces_on_scan`).
- [x] A path outside the allowed roots is refused with a named code, reusing `validate_relative` (`options.rs:171-187` via `DownloadManager::managed_file`).
- [x] An existing destination is refused, not overwritten; the source file is byte-identical after the call (`import_refusals_leave_no_bytes`).
- [x] The imported entry appears in `GET /v1/catalog` after the next scan (the route fires the shared rescan signal; the fixture asserts the entry and its provenance via `/v1/models`).
- [x] The route requires `admin` scope (`/v1/models/import` added to the admin rule in `routes/middleware.rs`) and performs no registry mutation on rejection.

## Verified (2026-12-13, lane feat/next-lane-c-2026-12-13)

PROVENANCE NOTE: `user_supplied` is recorded only via the registry scan default
(`registry::provenance::evaluate` writes `user_supplied` for every non-HF-cache file);
the import route writes no provenance row of its own. The sidecar digest origin is
`local` (honkbox computed it; no publisher claim exists), so it is deliberately
excluded from bundle provenance by `artifact_sha256`.

Gates: `cargo test --locked -p honkbox-server --test downloads` 518 passed/0 failed/1
ignored; clippy api-types + server `-D warnings` 0; fmt 0; typecheck/padding/size 0;
api-types ts-rs export 0; `bun scripts/codegen-openapi-check.ts` 0.
`bun run test:server` ATTEMPTED 2026-12-13 on the lane tip, did NOT pass for an
environment reason: two runs both failed at the link step (`ld terminated with
signal 7 [Bus error]`; first on test `location_panorama`, then `fizgig`) with the
shared 85G /tmp zram at 100% while concurrent lanes were building. It remains the
one outstanding gate; the ticket stays `in-progress`.

B6 closeout attempt (2026-12-14): `bun run test:server` EXIT 101 — deterministic assertion failure in the unrelated `cache_unknown_identity` binary (`lora_digest_changes_and_missing_adapter_bypass`: 501 vs 200 at tests/cache_unknown_identity.rs:355, reproduced twice; owning ticket TASK-cache-unknown-identity-miss), so the full-suite gate is still not green and this ticket stays `in-progress`. Scoped evidence from the same window: `cargo test --locked -p honkbox-server --test downloads` EXIT 0 (520 passed/0 failed/1 ignored) and `bun run codegen:check` EXIT 0 / `bun run check` EXIT 0. Flip owed once test:server is green (or the cache-identity failure is fixed and the run re-verified).
B6 closeout (2026-12-17): `bun run test:server` EXIT 0 (504 s, every test binary 0 failed) with the queue/idol shared-gate fix in the tree; log `.tmp/b6-test-server-2026-12-17k.log`. Full-suite gate green; status flipped to done.

## Non-goals

- No air-gap bundle format (OD-06), no quota/pinning, no provenance guessing, no licence determination.
