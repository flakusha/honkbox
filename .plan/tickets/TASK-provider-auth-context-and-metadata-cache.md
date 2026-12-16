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
- [x] The cache TTL is bounded and explicit; a stale entry is not served past it. (cache slice: `routes/model_catalog_search.rs` — `CATALOG_METADATA_TTL` 300s, `CATALOG_METADATA_MAX_ENTRIES` 128, TTL+LRU, success-only; fixtures in `routes/model_catalog_search/tests.rs` + `tests/model_catalog_cache.rs`)

2026-12-16 (T3 cache slice, cut-t3-catalog-cache): implemented the bounded in-process provider-metadata cache only — TTL 300s (`CATALOG_METADATA_TTL`), capacity 128 with LRU eviction (`CATALOG_METADATA_MAX_ENTRIES`), success-only (errors/4xx/5xx/timeout never cached), keys = base + normalized query + limit (or source + repo id), no token/secret in any key or value, no startup crawl or background sync. Files: `crates/server/src/routes/model_catalog_search.rs`, `crates/server/src/routes/model_catalog_search/tests.rs`, new `crates/server/tests/model_catalog_cache.rs`. Written UNVERIFIED (no cargo by operator order); owed gate `cargo test --locked -p honkbox-server model_catalog`. Precedence-chain and sentinel-token boxes remain open (out of this slice).

## Non-goals

- No secrets vault, no per-user OAuth, no host-scoping change (that is `BUG-download-bearer-host-scoping`), no
  universal `WeightProvider` trait.
