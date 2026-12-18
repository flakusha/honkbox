<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Operator token-env defaults and a bounded provider-metadata cache

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P2
Epic: epic-model-discovery
Owner: auth-fixtures (lane feat/auth-fixtures-2026-12-18)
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

- [x] The precedence chain is exercised by fixtures for all three arms. (`tests/download_contract_http.rs::token_precedence_request_beats_default_beats_anonymous` — request `token_env` beats the `[downloads]` operator default, the operator default applies when the request names nothing, neither → anonymous with no Authorization header; verified via `cargo test --locked -p honkbox-server --test download_contract_http` EXIT 0, 694 passed / 0 failed / 1 ignored)
- [x] A sentinel token value appears in no DTO, log line, cache entry or sidecar (one fixture asserts all four). (`tests/download_contract_http.rs::sentinel_value_absent_from_dto_log_cache_entry_and_sidecar` — log capture via a process-global tracing-subscriber `fmt` writer installed once (`set_global_default`), coverage of spawned download work proven by a probe emitted inside `tokio::spawn` before the absence assertions, and then the DTO JSON, `.part.meta.json` sidecar surviving a deliberately truncated fetch, and a provider-metadata cache entry (second identical `search_models` provably served from the bounded cache, provider hit count 1) all sentinel-free; same EXIT 0 gate)
- [x] Private/gated fake-provider metadata succeeds with a token, and anonymous remains the default. (`tests/download_contract_http.rs::gated_metadata_succeeds_with_token_and_fails_closed_anonymous` — gated mock 401s anonymous metadata; with a token the download commits; anonymous enqueue fails closed with `EnqueueError::Metadata`. The HF metadata call `hf_sibling_info` now threads the credential exactly like the GitHub/ModelScope arms; `None` sends no header so anonymous callers are unchanged; same EXIT 0 gate)
- [x] No startup crawl occurs (a fixture proves zero requests before the first user action). (`tests/download_contract_http.rs::zero_provider_requests_before_first_user_action` — manager + HTTP server up + unrelated `/v1/jobs` request → provider hit count 0; the enqueue then reaches the provider exactly twice (metadata + resolve); same EXIT 0 gate)
- [x] The cache TTL is bounded and explicit; a stale entry is not served past it. (cache slice: `routes/model_catalog_search.rs` — `CATALOG_METADATA_TTL` 300s, `CATALOG_METADATA_MAX_ENTRIES` 128, TTL+LRU, success-only; fixtures in `routes/model_catalog_search/tests.rs` + `tests/model_catalog_cache.rs`)

2026-12-16 (T3 cache slice, cut-t3-catalog-cache): implemented the bounded in-process provider-metadata cache only — TTL 300s (`CATALOG_METADATA_TTL`), capacity 128 with LRU eviction (`CATALOG_METADATA_MAX_ENTRIES`), success-only (errors/4xx/5xx/timeout never cached), keys = base + normalized query + limit (or source + repo id), no token/secret in any key or value, no startup crawl or background sync. Files: `crates/server/src/routes/model_catalog_search.rs`, `crates/server/src/routes/model_catalog_search/tests.rs`, new `crates/server/tests/model_catalog_cache.rs`. Written UNVERIFIED (no cargo by operator order); owed gate `cargo test --locked -p honkbox-server model_catalog`. Precedence-chain and sentinel-token boxes remain open (out of this slice).

2026-12-18 (precedence/sentinel/gated/zero-crawl slice, feat/auth-fixtures-2026-12-18): four fixtures added in `tests/download_contract_http.rs`; `crates/server/src/downloads/manager.rs` `hf_sibling_info` gained the optional token param mirroring GitHub/ModelScope (no behavior change for anonymous callers). Gates (flock + `CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `--locked`): `cargo test --locked -p honkbox-server --test download_contract_http --test model_catalog_cache` EXIT 0 (694/0/1i + 21/0); `cargo fmt --all -- --check` EXIT 0; `cargo clippy --locked -p honkbox-server --test download_contract_http --test model_catalog_cache -- -D warnings` EXIT 101 with ONLY pre-existing findings outside this lane (`src/routes/images_edit.rs:133` function too many lines, `src/routes/middleware.rs:61` and `:73` single-char string pattern) — zero diagnostics in the files touched here.

## Non-goals

- No secrets vault, no per-user OAuth, no host-scoping change (that is `BUG-download-bearer-host-scoping`), no
  universal `WeightProvider` trait.
