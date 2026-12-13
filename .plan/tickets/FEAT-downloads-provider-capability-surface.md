<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Honest per-provider download capability advertisement

<!-- markdownlint-disable MD013 MD034 -->

Status: done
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
- [x] The existing `Capabilities.model_catalog_search` snapshot test still passes.

## Verified (2026-12-13, lane feat/next-lane-c-2026-12-13)

Box 5 was blocked by golden-fixture drift, closed 2026-12-13 on
feat/next-lane-c-2026-12-13: the fixture
`crates/server/tests/fixtures/capabilities-v1.paths` (line 65) was last refreshed
2026-12-08 (`6ed98ff5`) while the `model_catalog_search` wiring landed 2026-12-11
(`2437a6ae`); the missing leaf `model_catalog_search.sources` was added (the golden
is an exhaustive key-path list; alphabetical position between `mesh.upstreams` and
`models`). Gates on the final tip: `cargo test --locked -p honkbox-server --test
capabilities` 509 passed/0 failed/1 ignored; `cargo fmt --all -- --check` 0;
`bun run plan:index:validate` 0; markdownlint (touched tickets) 0.
`bun run test:server` NOT RUN to completion: two attempts on 2026-12-13 both died
at link (`ld terminated with signal 7 [Bus error]`, tests `location_panorama` then
`fizgig`) with the 85G /tmp zram at 100% from concurrent lane builds; the
per-target gates it subsumes ran green individually.

## Non-goals

- No new provider, no provider adapter, no change to `/v1/downloads*` authorization, no marketplace accounts.
