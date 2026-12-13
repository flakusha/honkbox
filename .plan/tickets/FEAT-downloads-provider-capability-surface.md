<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Honest per-provider download capability advertisement

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: `/v1/capabilities` reports, for implemented download providers only, what integrity, resume and rate-limit behaviour each one actually has, outside the all-admin `/v1/downloads*` prefix.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (G-5, §8.3, §12 draft 7), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C07), `.plan/tickets/TASK-download-options-contract.md:107-109`, `.plan/epics/epic-capabilities-contract.md:29`, `crates/api-types/src/api/downloads.rs:56-65`, `crates/server/src/routes/middleware.rs:147-162`
Resources: no network; capability snapshot fixtures

## Context

`[FACT]` `TASK-download-options-contract.md:107-109` defers the capability advertisement until the validator and
route behaviour land, and `:24-25` reserves `comfyui_node`/`llama_server` as unimplemented. `[INFERENCE]` The
vocabulary exists; it is simply not exposed, so a client cannot ask what honkbox can fetch.

## Change

- Add an additive optional `downloads` block to `GET /v1/capabilities`.
- One row per **implemented** provider (`hf`, `direct`); reserved providers are listed as not implemented.
- Each row carries `integrity` (`digest` / `etag_only` / `none`), `resume`, and `rate_limit_policy`.
- The block is never mounted under `/v1/downloads*` (all-admin, `routes/middleware.rs:147-162`).

## Acceptance criteria

- [x] `GET /v1/capabilities` gains the additive optional `downloads` block listing only implemented providers.
- [x] Each row carries `integrity`, `resume` and `rate_limit_policy`, and reserved providers are marked not implemented.
- [x] The block is not reachable under the `/v1/downloads*` prefix (published only on `/v1/capabilities`; the prefix stays all-admin verb routes).
- [x] `bun run codegen:check` is green after the api-types addition (api-types ts-rs export + `bun scripts/codegen-openapi-check.ts` 0; committed gen diff empty).
- [ ] The existing `Capabilities.model_catalog_search` snapshot test still passes.

## Verified (2026-12-13, lane feat/next-lane-c-2026-12-13)

Box 5 is BLOCKED BY PRE-EXISTING DRIFT, not this change: the golden key-path fixture
`crates/server/tests/fixtures/capabilities-v1.paths` was last refreshed 2026-12-08
(`6ed98ff5`) while the `model_catalog_search` capability wiring landed 2026-12-11
(`2437a6ae`), so `capabilities_key_paths_match_golden_fixture` fails on master too with
exactly one missing path `model_catalog_search.sources`. The fixture edit owned by this
ticket added only `downloads.providers`. Gates: `cargo test -p honkbox-server --test
capabilities` 508 passed/1 failed (the golden fixture test only; the new
`downloads_capability_rows_are_honest` test passes), `cargo test -p honkbox-server --test
downloads` 518 passed/0 failed, clippy api-types + server `-D warnings` 0, fmt 0,
typecheck/padding/size 0. Commit: <see LANE file tip>.

## Non-goals

- No new provider, no provider adapter, no change to `/v1/downloads*` authorization, no marketplace accounts.
