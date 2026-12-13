<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: `Authorization` is forwarded to a redirect host that is not the provider

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P1
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: a provider bearer header is only sent to the provider's own host; a redirect to a different host drops the header and records that it did.
Verification: `cargo test --locked -p honkbox-server --test downloads`, `bun run test:server`, `bun run check`
Links: `.plan/tickets/TASK-upscale-hf-token-knob.md:8,40-43`, `crates/server/src/downloads/resume.rs:159-163`, `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§7 row), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C16)
Resources: local `TcpListener` fixtures with two distinct hosts; sentinel credential values, never real tokens

## Context

`[FACT]` `TASK-upscale-hf-token-knob.md` is `**Status:** Done` and records at `:39` that host-scoping to
`huggingface.co` was **not** added; `resume.rs:159-163` attaches `Authorization` without host scoping. Combined
with the redirect fix in `BUG-download-hf-resolve-redirect-guard`, a resolved URL on a third-party host would
receive the operator's provider credential.

## Change

- Scope the bearer header to the provider host that the adapter resolved.
- On a cross-host redirect, drop the header, continue unauthenticated, and record the drop in the download state.
- Never log or persist the credential value; the existing `token_env` name-only rule is unchanged.

## Acceptance criteria

- [ ] A two-host fixture proves the `Authorization` header is present on the provider host and absent on the redirect host.
- [ ] The download state records that the header was dropped, with a named reason.
- [ ] A sentinel credential value appears in no DTO, log line, sidecar or error string (one fixture).
- [ ] The existing `token_env` name-only validation and the admin-scope boundary of `/v1/downloads*` are unchanged.

## Non-goals

- No new credential store, no per-user OAuth, no change to which providers are implemented.
