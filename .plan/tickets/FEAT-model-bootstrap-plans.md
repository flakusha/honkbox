<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Named curated bootstrap profiles over the existing download plans

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-model-discovery
Owner: unassigned
Acceptance: a named bootstrap profile expands into exact artifacts, aggregates the existing per-item dry-runs, and enqueues through the existing `POST /v1/downloads` — with no second downloader and no bytes fetched before an explicit submit.
Verification: `cargo test --locked -p honkbox-server --bin honkbox downloads`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ModelLoadingManagement.md` (§8 wave 1, aggregate dry-run), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C14), `.plan/epics/epic-model-discovery.md:12`, `.plan/tickets/FEAT-remote-model-catalog-search.md`, `.plan/tickets/TASK-download-options-contract.md`
Resources: fake provider HTTP fixtures; no live provider calls, no tokens

## Context

`[FACT]` honkbox has per-artifact dry-run and a managed download manager, but no way to say "give me the local
image stack". `[INFERENCE]` A bootstrap profile is composition over existing plans, not a new acquisition path.
`[UNKNOWN]` Whether a curated row may auto-install without an immutable revision + digest is OD-31.

## Change

- A named profile expands curated roles into exact artifacts/components.
- Aggregate the existing per-item dry-runs into one plan with explicit byte accounting.
- Enqueue every item through the existing `POST /v1/downloads`; no second downloader, no new route family.
- Cancellation leaves no published partial tree.

## Acceptance criteria

- [ ] Duplicate and already-installed items dedupe by verified identity.
- [ ] A destination conflict refuses **before** enqueue with a named error.
- [ ] The aggregate dry-run states bytes-to-transfer, already-present bytes and unknown sizes explicitly.
- [ ] Cancellation leaves no published partial tree.
- [ ] Every item enqueues through the existing `POST /v1/downloads`; a test proves no second downloader path exists.
- [ ] No curated row may auto-install without an immutable revision + digest unless OD-31 says otherwise; the ticket records the decision it was given.

## Non-goals

- No marketplace accounts or payments, no background crawl, no model ranking ML, no new provider.
