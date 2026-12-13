<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: `POST /v1/downloads/verify` re-hashes a managed file

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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

- [ ] A fixture with a flipped byte returns `failed` and the file is still present afterwards.
- [ ] A file whose sidecar stamp no longer matches is re-hashed rather than trusted.
- [ ] The verb is registered in `salvo_routes/health_downloads.rs` and in `routes/openapi.rs` `paths(...)`, so `bun run codegen:check` covers it.
- [ ] The route requires `admin` scope and mutates no registry row on rejection.
- [ ] It does not duplicate `TASK-remote-model-hash-lookup-refresh` (that ticket looks a hash up remotely; this one re-hashes local bytes).

## Non-goals

- No automatic repair, no deletion, no background scrubbing schedule, no second verification vocabulary.
