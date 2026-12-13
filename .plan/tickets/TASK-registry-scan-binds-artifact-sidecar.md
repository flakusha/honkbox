<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Bind the catalog entry to the artifact sidecar's stamp at scan time

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: a registry scan prefers the artifact sidecar's digest when its recorded size+mtime stamp still matches, and recomputes otherwise, without hashing every large weight by default.
Verification: `cargo test --locked -p honkbox-registry`, `bun run test:registry`, `bun run test:server`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (§2.4, F-5), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C11), `crates/server/src/downloads/artifact_digest.rs:40-44,109-140`, `crates/registry/src/lib.rs:709` (`scan_one`), `.plan/tickets/TASK-model-provenance-contract.md:36-37`
Resources: per-test registry DB and temp model roots; small fixtures

## Context

`[FACT]` `TASK-model-provenance-contract.md:36-37` forbids hashing every large weight during a catalog scan and
allows a digest only when verified or supplied by trusted local metadata. `[INFERENCE]` The sidecar written at
download time is exactly that trusted local metadata, and binding the scan to its stamp is what makes the
"do not re-hash" rule affordable. `[FACT]` The residual gap — a replacement that preserves both length and mtime —
is documented at `artifact_digest.rs:40-44` and must stay documented.

## Change

- `scan_one` prefers the sidecar digest when the recorded size+mtime stamp matches; otherwise it recomputes.
- A same-path replacement with a changed stamp invalidates the cached digest.
- The length+mtime-preserving replacement gap stays documented, not claimed closed.

## Acceptance criteria

- [ ] A scan of a file whose sidecar stamp matches reuses the sidecar digest (fixture).
- [ ] A same-path replacement with a changed stamp invalidates the cached digest and triggers a recompute (fixture).
- [ ] The length+mtime-preserving replacement gap is documented in the ticket and in code comments, not claimed closed.
- [ ] `cargo test --locked -p honkbox-registry` is green and no scan fixture starts hashing a large weight by default.

## Non-goals

- No new digest algorithm (OD-09), no BLAKE3, no remote lookup (that is `TASK-remote-model-hash-lookup-refresh`).
