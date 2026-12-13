<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Operator token-env defaults and a bounded provider-metadata cache

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-model-discovery
Owner: unassigned
Acceptance: provider credentials resolve server-side in a documented precedence, a sentinel value never appears in any DTO, log, cache entry or sidecar, and provider metadata is cached with a bounded TTL with no startup crawl.
Verification: `cargo test --locked -p honkbox-server --bin honkbox model_catalog`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ModelLoadingManagement.md` (§8 wave 2, credential precedence, metadata record), `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (DL:26, DL:34), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C16), `.plan/tickets/FEAT-remote-model-catalog-search.md:43`, `.plan/tickets/TASK-download-options-contract.md:50-60`
Resources: fake provider HTTP fixtures; process-environment indirection with a sentinel value

## Context

`[FACT]` `token_env` is a **name** only and is resolved inside the adapter at fetch time
(`TASK-download-options-contract.md:50-60`); there is no operator default, so every request must name it.
`[FACT]` `FEAT-remote-model-catalog-search.md:43` already allows "optional short-lived cache/TTL … but no
background crawl/sync". `[UNKNOWN]` Whether an operator default should exist at all is OD-30.

## Change

- Resolve credentials in a documented precedence: request `token_env` → operator default → anonymous.
- A sentinel credential value never appears in a DTO, log line, cache entry or sidecar.
- A bounded provider-metadata cache with an explicit TTL; no startup crawl, no background sync.
- Private/gated fake-provider metadata works with a token; anonymous stays the default.

## Acceptance criteria

- [ ] The precedence chain is exercised by fixtures for all three arms.
- [ ] A sentinel token value appears in no DTO, log line, cache entry or sidecar (one fixture asserts all four).
- [ ] Private/gated fake-provider metadata succeeds with a token, and anonymous remains the default.
- [ ] No startup crawl occurs (a fixture proves zero requests before the first user action).
- [ ] The cache TTL is bounded and explicit; a stale entry is not served past it.

## Non-goals

- No secrets vault, no per-user OAuth, no host-scoping change (that is `BUG-download-bearer-host-scoping`), no
  universal `WeightProvider` trait.
