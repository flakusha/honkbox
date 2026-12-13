<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Bind the catalog entry to the artifact sidecar's stamp at scan time

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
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

- [ ] A scan of a file whose sidecar stamp matches reuses the sidecar digest (fixture written but never executed: `artifact_meta::tests::scan_surfaces_matching_sidecar_digest`).
- [ ] A same-path replacement with a changed stamp invalidates the cached digest and triggers a recompute (fixtures written but never executed: `artifact_meta::tests::size_mismatch_yields_no_digest`, `mtime_mismatch_yields_no_digest` — the scan claims NO digest for a stale stamp, so the next verified hash in the server recomputes; the scan itself never hashes a weight by default).
- [x] The length+mtime-preserving replacement gap is documented in the ticket and in code comments (`crates/registry/src/artifact_meta.rs` module docs), not claimed closed.
- [ ] `cargo test --locked -p honkbox-registry` is green and no scan fixture starts hashing a large weight by default.

## Verified (2026-12-13, partial — build gates NOT RUN by operator priority "skip tests for now, focus only on codegen, clean build folders")

Ran (exit codes):

- `cargo fmt -p honkbox-registry -- --check` — EXIT 0 (package-scoped; `cargo fmt --all -- --check` EXIT 1 on PRE-EXISTING drift in `crates/server/src/model_formats.rs:133`, `crates/server/src/routes/blender.rs:18,612,624` — not this lane's files).
- `bun run plan:index:validate` — EXIT 0 (34 epics, 539 tickets).
- `markdownlint-cli2` on this ticket — EXIT 0 (0 issues).

NOT RUN (named per operator priority):

- `cargo test --locked -p honkbox-registry` (six new tests in `crates/registry/src/artifact_meta/tests.rs` written, never executed)
- `cargo clippy --locked -p honkbox-registry --all-targets -- -D warnings`
- `bun run test:registry`, `bun run test:server` (ticket Verification line)
- tests written, not executed; DIGEST fixture length corrected in the follow-up commit

Implementation: `crates/registry/src/artifact_meta.rs` (sidecar digest lookup mirroring the server stamp rule) + `FoundModel::sha256`/`sidecar_sha256`, `CatalogEntry::sha256` accessors in `crates/registry/src/lib.rs`. Compile-correctness by reading only; rustc has NOT seen this code.

## Non-goals

- No new digest algorithm (OD-09), no BLAKE3, no remote lookup (that is `TASK-remote-model-hash-lookup-refresh`).
