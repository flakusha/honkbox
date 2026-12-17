<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: `POST /v1/downloads/verify` re-hashes a managed file

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P3
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: an admin-authorized verb recomputes the SHA-256 of a managed file and sets the existing verification state to verified or failed without ever deleting bytes.
Verification: `cargo test --locked -p honkbox-server --test downloads`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (§8.2 verb table, §12 draft 10), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C10), `crates/server/src/downloads/artifact_digest.rs:109-140`, `crates/server/src/salvo_routes/health_downloads.rs`, `crates/server/src/routes/openapi.rs`, `TASK-download-job-state-ux-enrichment.md`
Resources: per-test temp model roots; small fixtures with a deliberately flipped byte

## Context

`[FACT]` `DownloadVerificationState` and `digest_source` already exist (`TASK-download-job-state-ux-enrichment.md`
Outcome), but nothing re-hashes a committed file on demand. `[INFERENCE]` The only current way to learn that a
managed file rotted is to delete it and download again.

## Change

- Add `POST /v1/downloads/verify` (admin scope) that recomputes SHA-256 for a named managed file.
- Set `DownloadVerificationState` to verified or failed and record the digest source.
- A file whose sidecar stamp no longer matches is re-hashed rather than trusted.
- A mismatch never deletes or repairs the file.

## Acceptance criteria

- [x] A fixture with a flipped byte returns `failed` and the file is still present afterwards (`verify_flipped_byte_fails_and_keeps_file`).
- [x] A file whose sidecar stamp no longer matches is re-hashed rather than trusted (`verify_rehashes_stale_stamp`).
- [x] The verb is registered in `salvo_routes/health_downloads.rs` (before the `{id}` catch-all) and in `routes/openapi.rs` `paths(...)`; codegen covers it.
- [x] The route requires `admin` scope (every `/v1/downloads*` path is admin, `routes/middleware.rs`) and mutates no registry row on rejection (`verify_rejections_mutate_nothing`).
- [x] It does not duplicate `TASK-remote-model-hash-lookup-refresh` (that ticket looks a hash up remotely; this one re-hashes local bytes).

## Verified (2026-12-13, lane feat/next-lane-c-2026-12-13)

Gates: `cargo test --locked -p honkbox-server --test downloads` 518 passed/0 failed/1
ignored (7 new tests incl. the observables above); clippy api-types + server
`-D warnings` 0; `cargo fmt --all -- --check` 0; api-types ts-rs export 0;
`bun scripts/codegen-openapi-check.ts` 0; typecheck/padding/size 0.
`bun run test:server` ATTEMPTED 2026-12-13 on the lane tip, did NOT pass for an
environment reason: two runs both failed at the link step (`ld terminated with
signal 7 [Bus error]`; first on test `location_panorama`, then `fizgig`) with the
shared 85G /tmp zram at 100% while concurrent lanes were building. It remains the
one outstanding gate; the ticket stays `in-progress`.

B6 closeout attempt (2026-12-14): `bun run test:server` EXIT 101 — deterministic assertion failure in the unrelated `cache_unknown_identity` binary (`lora_digest_changes_and_missing_adapter_bypass`: 501 vs 200 at tests/cache_unknown_identity.rs:355, reproduced twice; owning ticket TASK-cache-unknown-identity-miss), so the full-suite gate is still not green and this ticket stays `in-progress`. Scoped evidence from the same window: `cargo test --locked -p honkbox-server --test downloads` EXIT 0 (520 passed/0 failed/1 ignored) and `bun run codegen:check` EXIT 0 / `bun run check` EXIT 0. Flip owed once test:server is green (or the cache-identity failure is fixed and the run re-verified).
B6 closeout (2026-12-17): `bun run test:server` EXIT 0 (504 s, every test binary 0 failed) with the queue/idol shared-gate fix in the tree; log `.tmp/b6-test-server-2026-12-17k.log`. Full-suite gate green; status flipped to done.

## Non-goals

- No automatic repair, no deletion, no background scrubbing schedule, no second verification vocabulary.
