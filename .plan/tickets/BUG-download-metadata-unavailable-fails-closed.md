<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: A failed provider-metadata call downgrades a download to unverified

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P0
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: a provider-metadata failure on the single-file path fails the enqueue with a named class instead of proceeding without a source digest, and "metadata unavailable" is distinguishable from "metadata publishes no digest".
Verification: `cargo test --locked -p honkbox-server --test downloads --test download_options`, `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (F-3, §12 draft 2), `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (F-3 cross-check), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C02), `crates/server/src/downloads/manager.rs:1107-1128`, `crates/server/src/downloads/adapters.rs:410-417`, `crates/server/src/downloads/staged_tree.rs:509-521`, `TASK-download-options-contract.md:146-148`
Resources: per-test temp model roots, fake metadata fixtures; no live Hub traffic

## Context

`[FACT]` `TASK-download-options-contract.md:146-148` already makes the **tree** path fail closed when repo
metadata is unavailable. `[INFERENCE]` The **single-file** path can still degrade to "no source checksum" when the
sibling-metadata call fails, which makes a verified-looking download unverifiable without saying so.
`[UNKNOWN]` Xet-backed repositories publish `xetHash`, whose reconciliation with the sha256 sidecar is unresolved.

## Change

- Distinguish two named outcomes: metadata **unavailable** (fail the enqueue) and metadata **publishes no digest**
  (proceed only in the state the verification vocabulary already names).
- Read `lfs.oid` and `lfs.sha256` through one helper, asserted by one fixture per field.
- The tree path's per-component `Option` digest (`adapters.rs:410-417`) must not land as `NotRequested` for a
  component the provider did publish.

## Acceptance criteria

- [ ] A fixture whose sibling-metadata call returns `500` makes the enqueue fail with a new named failure class — not `NetworkTransient`, not a silent proceed.
- [ ] A fixture whose metadata succeeds but publishes no digest yields a state distinct from "metadata unavailable".
- [ ] The tree path's per-component digest no longer lands as `NotRequested` for a component the provider published.
- [ ] `lfs.oid` and `lfs.sha256` are read through one helper, with one fixture per field.
- [ ] The "is an unverified download allowed at all" policy is **not** decided here: it is OD-02, and this ticket must not add a refusal-or-badge rule until it is answered.
- [ ] Xet `xetHash` is recorded as an open question in the ticket, not as a passing criterion.

## Non-goals

- No new verification vocabulary, no policy decision on unverified downloads, no provider adapter, no live fetch.
