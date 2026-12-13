<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Turn the header-only SPZ gate into a real reader

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: the SPZ reader accepts and rejects exactly the fixture set today's header-only gate accepts and rejects, and additionally reports point count, SH degree and coordinate family as fields — with no new reject codes for them.
Verification: `cargo test --locked -p honkbox-server --bin honkbox splat`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (splat section, step 4), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C33), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 12: `crates/server/src/model_formats/splat_spz.rs:49-60` validates the v4 NGSP magic only), `.plan/tickets/TASK-model-format-validation.md` (done)
Resources: small SPZ fixtures (v4, gzip-wrapped v1–v3, truncated); no external tools

## Context

`[FACT]` `splat_spz.rs:49-60` validates the v4 `NGSP` magic and nothing else; no point-decoder or reader ticket
exists. `[UNKNOWN]` The `nianticlabs/spz` repository licence is unresolved in the IO research — no sidecar binary
may be adopted until it is read.

## Change

- Parse the SPZ payload in-process and keep the accept/reject set identical to today's header gate.
- Report point count, SH degree and coordinate family as **fields**, not as new reject codes.
- Handle or explicitly refuse a v1–v3 gzip-wrapped stream, per the upstream README.

## Acceptance criteria

- [ ] The reader accepts and rejects exactly the same fixture set as today's header-only gate.
- [ ] Point count, SH degree and coordinate family are reported as fields; no new reject codes are introduced for them.
- [ ] A v1–v3 gzip-wrapped stream is either handled or refused explicitly, with the choice recorded.
- [ ] No sidecar binary is adopted while the `nianticlabs/spz` licence is `[UNKNOWN]`; the ticket names the licence read as the unblocking step.

## Non-goals

- No splat→mesh conversion, no training, no viewer work, no second splat format.
