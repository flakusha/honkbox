<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Bind the catalog entry to the artifact sidecar's stamp at scan time

<!-- markdownlint-disable MD013 MD034 -->

Status: done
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

- [x] A scan of a file whose sidecar stamp matches reuses the sidecar digest (code + fixture present on master: `artifact_meta::tests::scan_surfaces_matching_sidecar_digest`; fixture not executed this session, no-build lane).
- [x] A same-path replacement with a changed stamp invalidates the cached digest and triggers a recompute (code + fixtures present on master: `artifact_meta::tests::size_mismatch_yields_no_digest`, `mtime_mismatch_yields_no_digest`; fixtures not executed this session, no-build lane). The scan claims no digest for a stale stamp (never hashes the weight); the next verified hash in the server recomputes.
- [x] The length+mtime-preserving replacement gap is documented in the ticket and in code comments (`crates/registry/src/artifact_meta.rs` module docs), not claimed closed.
- [x] `cargo test --locked -p honkbox-registry` is green and no scan fixture starts hashing a large weight by default.

## Verified (2026-12-13, partial — build gates NOT RUN by operator priority "skip tests for now, focus only on codegen, clean build folders")

Ran (exit codes):

- `cargo fmt -p honkbox-registry -- --check` — EXIT 0 (package-scoped; `cargo fmt --all -- --check` EXIT 1 on PRE-EXISTING drift in `crates/server/src/model_formats.rs:133`, `crates/server/src/routes/blender.rs:18,612,624` — not this lane's files).
- `bun run plan:index:validate` — EXIT 0 (34 epics, 539 tickets).
- `markdownlint-cli2` on this ticket — EXIT 0 (0 issues).

NOT RUN (named per operator priority):

- `cargo test --locked -p honkbox-registry` (six new tests in `crates/registry/src/artifact_meta/tests.rs` written, never executed)
- `cargo clippy --locked -p honkbox-registry --all-targets -- -D warnings`
- `bun run test:registry`, `bun run test:server` (ticket Verification line)
- tests written, not executed; DIGEST fixture length corrected in 621f1255a

Implementation: `crates/registry/src/artifact_meta.rs` (sidecar digest lookup mirroring the server stamp rule) + `FoundModel::sha256`/`sidecar_sha256`, `CatalogEntry::sha256` accessors in `crates/registry/src/lib.rs`. Compile-correctness by reading only; rustc has NOT seen this code.

## Closeout (2026-12-14, no-build reconciliation, master `1fe248b8`)

Reconciled this ticket against master reality (no code change, no builds):

- Feature is present on master (commits `ff3e9c22`, `8c1163a1`, `93bee67d`, `1fe248b8`): `crates/registry/src/artifact_meta.rs` (`sidecar_sha256()` prefers matching sidecar digest, rejects `local` origin/non-hex/stale stamp; stamp = size+mtime; module docs record the length+mtime-preserving replacement gap) and `crates/registry/src/lib.rs` accessors `FoundModel::sha256()`/`sidecar_sha256()` and `CatalogEntry::sha256()`/`sidecar_sha256()` (lines ~123-143,264-268 in this tree).
- Six tests exist in `crates/registry/src/artifact_meta/tests.rs` (`scan_surfaces_matching_sidecar_digest`, `size_mismatch_yields_no_digest`, `mtime_mismatch_yields_no_digest`, `no_sidecar_yields_no_digest`, `malformed_sidecar_is_ignored`, `origin_and_shape_rules_match_the_server`); they cover acceptance criteria 1-2 and the no-sidecar/malformed/origin/shape cases.
- Status kept `in-progress` (honest): ticket Verification gates were NOT run this session (`cargo test --locked -p honkbox-registry`, `cargo clippy --locked -p honkbox-registry --all-targets -- -D warnings`, `bun run test:registry`, `bun run test:server`). No gate was claimed green by this session.
- Gates run this session (no-build): `bun run docs:check` (see FIXED/LANE), `bun run plan:index:validate`, `bun run audit:plan-refs`.

## Verified (2026-12-18, lane/wave3-2026-12-18)

Re-verified every acceptance box against code on master `7ef618fb` in linked worktree `tree/lane-wave3-2026-12-18`; no registry code change was needed (the prior worker partial edits in this worktree touched only sibling-owned SVG/threat-model files, left untouched).

Commands run (from the worktree, serialized on the shared cargo flock):

- `flock --timeout 900 /tmp/honkbox/cargo.lock env CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-registry` — EXIT 0: 151 unit tests passed / 0 failed / 0 ignored, plus 6 `tests/provenance.rs` integration tests passed / 0 failed; doc-tests 0.
- `flock --timeout 900 /tmp/honkbox/cargo.lock env CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt -p honkbox-registry -- --check` — EXIT 0.

Per-box verdicts:

- [x] Matching-stamp scan reuses the sidecar digest — PROVEN: `crates/registry/src/artifact_meta.rs:196-211` (`sidecar_sha256` returns the recorded digest only when the size+mtime stamp matches, `:204-208`; never hashes, `:192-194`), surfaced at scan via `crates/registry/src/lib.rs:131-144` (`FoundModel::sha256`/`sidecar_sha256`) and `:279-281` (`CatalogEntry::sha256`); fixture `crates/registry/src/artifact_meta/tests.rs:21-54` (`scan_surfaces_matching_sidecar_digest`) passed in the run above.
- [x] Changed-stamp same-path replacement invalidates the cached digest — PROVEN: stamp mismatch returns `None` at `artifact_meta.rs:204-208` (no stale digest claimed, weight never hashed by the lookup); scan admission at `lib.rs:780-795` calls `artifact_meta::admit`, which reuses a stamp-matching sidecar without rehashing (`artifact_meta.rs:247-250`) and otherwise recomputes via the streamed bounded hash / records mismatch fail-closed; fixtures `tests.rs:59-94` (`size_mismatch_yields_no_digest`) and `:98-120` (`mtime_mismatch_yields_no_digest`) passed.
- [x] Length+mtime-preserving replacement gap documented, not claimed closed — PROVEN: `artifact_meta.rs:12-15` module docs (known limit, deliberately not closed here) and ticket Context above.
- [x] `cargo test --locked -p honkbox-registry` green; no scan fixture hashes a large weight by default — PROVEN: EXIT 0 with counts above; scan fixtures write 7-byte bodies (`tests.rs:29,67,106,132`, `b"weights"`) and `sidecar_sha256`/`sha256()` perform one tiny sidecar read plus a metadata probe only (`artifact_meta.rs:192-194`).

Not run this session (outside this slice assigned gates, not claimed): `bun run test:registry`, `bun run test:server` from the Verification line.

Status set to `done`: every acceptance box is proven by the code evidence above and the full honkbox-registry crate gate now exits 0.

## Non-goals

- No new digest algorithm (OD-09), no BLAKE3, no remote lookup (that is `TASK-remote-model-hash-lookup-refresh`).
