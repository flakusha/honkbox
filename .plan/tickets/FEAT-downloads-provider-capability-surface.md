<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Honest per-provider download capability advertisement

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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

- [ ] `GET /v1/capabilities` gains the additive optional `downloads` block listing only implemented providers.
- [ ] Each row carries `integrity`, `resume` and `rate_limit_policy`, and reserved providers are marked not implemented.
- [ ] The block is not reachable under the `/v1/downloads*` prefix.
- [ ] `bun run codegen:check` is green after the api-types addition.
- [ ] The existing `Capabilities.model_catalog_search` snapshot test still passes.

## Non-goals

- No new provider, no provider adapter, no change to `/v1/downloads*` authorization, no marketplace accounts.
