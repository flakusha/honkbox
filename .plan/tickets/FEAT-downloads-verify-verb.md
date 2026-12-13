<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: `POST /v1/downloads/verify` re-hashes a managed file

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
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
`bun run test:server` (this ticket's own Verification command) WAS NOT RUN: the shared
`/tmp/cargo-honkbox` had no space left (85G tmpfs at 100%). It is the REMAINING GATE;
the ticket stays `in-progress` until it runs. The per-target gates it subsumes ran
green individually.
The no-sidecar case returns `verified` with `expected_sha256` absent (the fresh local
digest is the only recorded truth); no sidecar is ever rewritten by the verb.


## Non-goals

- No automatic repair, no deletion, no background scrubbing schedule, no second verification vocabulary.
