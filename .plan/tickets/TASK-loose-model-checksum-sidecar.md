<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Checksum sidecar and admission hash for loose model files

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: a loose model file gets a checksum sidecar at admission, the admission hash is always computed with a bounded streamer, and a mismatch on an operator-placed file quarantines it for loading without deleting the bytes.
Verification: `cargo test --locked -p honkbox-registry`, `cargo test --locked -p honkbox-server --bin honkbox models`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-history-ledger-xdg-2026-12-13.md` (B1–B3), `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (DL:112-114), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C39), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§4 area-C gap: no checksum-reconciliation ticket), `.plan/tickets/TASK-shared-model-library.md` (done — digest/sidecar semantics), `.plan/tickets/TASK-model-provenance-contract.md` (done — `user_supplied` default)
Resources: per-test model roots with small fixtures and one deliberately mismatched sidecar

## Context

`[FACT]` The artifact store is content-addressed by construction, but loose model files admitted into a model root
have no checksum sidecar and no reconciliation ticket. `[UNKNOWN]` Hash throughput and second-pass cost are
unmeasured; the ticket must name the measurement rather than assert a number.

## Change

- Write `<file>.sha256.json` next to a loose model file at admission.
- Always compute the admission hash with a streamed, bounded buffer — never `read()` a whole model.
- A publisher-declared digest mismatch fails closed.
- An operator-placed file whose sidecar mismatches is marked `checksum_state: "mismatch"`, refused for inference
  paths, and **kept** — repair is never automatic.

## Acceptance criteria

- [ ] A loose model file gets a `<file>.sha256.json` sidecar at admission.
- [ ] The admission hash is always streamed with a bounded buffer (a fixture proves no whole-file read).
- [ ] A publisher-declared digest mismatch fails closed with a named code.
- [ ] An operator-placed mismatch sets `checksum_state: "mismatch"`, refuses the inference path and keeps the bytes.
- [ ] Repair is never automatic.
- [ ] Hash throughput and second-pass cost are named as **measurements to run**, not asserted.

## Non-goals

- No BLAKE3 second digest (OD-09), no automatic repair or deletion, no cross-store dedup ledger.
