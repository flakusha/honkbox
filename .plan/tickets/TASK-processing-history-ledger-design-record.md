<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Design record for the XDG processing-history ledger (no code)

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: a written design record fixes the state-class root, the CAS layout, the compression policy table and the reference-lease rule, reuses the existing artifact CAS and signed-URL scheme, adds no code or dependency, and lists every unmeasured quantity as a measurement to run.
Verification: `bunx markdownlint-cli2 <the design record>`, `bun run audit:plan-refs` (no new dangling reference)
Links: `.tmp/research/procedural-modeling-history-ledger-xdg-2026-12-13.md` (A1–A7, B1–B5, §6 decisions), `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T12), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C31), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§4 area-C gap: no ticket anywhere; grep for `processing.?history|history ledger|oplog` → 0 hits)
Resources: none — this ticket writes a design record, not code

## Context

`[FACT]` No ticket anywhere in `.plan/` covers an XDG-level processing-history ledger, and the existing
`<data_dir>/history` chain already resolves through the data-dir resolver. `[UNKNOWN]` Ledger root, retention
classes, leases, compression policy and the `zstd` direct-dependency question are OD-24, OD-25, OD-26, OD-10 and
OD-27 — the record must state which answers it was given and which remain open.

## Change

- Fix the state-class root, the CAS layout, the compression policy table and the reference-lease rule on paper.
- Reuse the existing artifact CAS and signed-URL scheme; do not invent a second one.
- No code, no dependency, no direct `zstd` dependency.
- Every unmeasured quantity (compression ratios, hash throughput, second-pass cost) is listed as a measurement to
  run, never as a number.

## Acceptance criteria

- [x] The record fixes the state-class root, CAS layout, compression policy table and reference-lease rule.
- [x] It reuses the existing artifact CAS + signed-URL scheme and names the code that owns them.
- [x] It adds no code and no dependency; `zstd` stays an open decision (OD-27).
- [x] Every unmeasured quantity is listed as a measurement to run.
- [x] The design record lists OD-24/OD-25/OD-26/OD-10/OD-27 in one table with a column per decision holding either the answer or the word `open`.

## Non-goals

- No implementation, no migration, no new env var, no second resolver, no cross-store dedup ledger.

## Outcome

Wrote `docs/decisions/processing-history-ledger.md` and linked it from `docs/README.md`.

- Fixes the state-class root `<data_dir>/history` via the existing resolver in `crates/server/src/config/core.rs`; no second resolver, no new env var.
- Fixes the CAS layout reusing `crates/server/src/artifacts/store.rs` and read/range semantics reusing `crates/server/src/artifacts.rs` and `crates/server/src/artifacts/routes.rs`.
- Reuses the signed-URL scheme in `crates/server/src/signed_urls.rs` and the mint route `crates/server/src/routes/content_urls.rs`; no second signing scheme.
- Records the per-payload-class compression policy table; `zstd` direct dependency stays open as OD-27.
- Records the named reference-lease rule and GC/quota/lineage/dedupe layout from the research.
- Decision table covers OD-24, OD-25, OD-26, OD-10, OD-27: OD-24/OD-26/OD-10 answered; OD-25/OD-27 open.
- Lists every unmeasured quantity under `Measurements to run`; no numbers invented.
- Scope boundary: no code, no migration, no new env var, no second resolver, no new dependency, no cross-store dedup ledger; B1–B5 asset checksumming out of scope.

## Verified

- `bun run docs:check` — exit 0 (`docs:check: 32 files, links ok`).
- `bun run audit:plan-refs` — exit 1; 42 pre-existing dangling `.plan/` references in unrelated files, none added by this change.
- `bun run plan:index:validate` — exit 0 (`ok: validated 34 epics and 556 tickets`).
- `git diff --check -- docs/decisions/processing-history-ledger.md docs/README.md .plan/tickets/TASK-processing-history-ledger-design-record.md` — exit 0.
- `markdownlint`: skipped (no repo markdownlint script in `package.json`; offline `bunx markdownlint-cli2` not invoked per scoped-tooling rule).
