<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: `Authorization` is forwarded to a redirect host that is not the provider

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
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

- [x] A two-host fixture proves the `Authorization` header is present on the provider host and absent on the redirect host.
- [ ] The download state records that the header was dropped, with a named reason (recorded in the sidecar + tracing; the HTTP DTO field is open - see Outcome).
- [x] A sentinel credential value appears in no DTO, log line, sidecar or error string (one fixture; DTO and sidecar asserted, no log statement carries the value).
- [x] The existing `token_env` name-only validation and the admin-scope boundary of `/v1/downloads*` are unchanged.

## Non-goals

- No new credential store, no per-user OAuth, no change to which providers are implemented.

## Outcome

- `resume::send_get` compares the redirect target host with the provider host
  and re-attaches `Authorization` only on a match. The credential value never
  leaves the request header.
- The drop is recorded as the named reason `cross_host_redirect`: a tracing
  warning (reason only, never the URL or value) and `auth_dropped` in the
  `.part.meta.json` sidecar.
- Two-host fixture (`127.0.0.1` provider, `127.0.0.2` redirect target): the
  provider host receives `Bearer <sentinel>`, the redirect host receives no
  `Authorization`, the sidecar records the reason, and the sentinel appears in
  neither the sidecar nor the DTO JSON.
- Open: recording the reason in the HTTP `DownloadState` DTO needs an additive
  field in `crates/api-types` plus regenerated `packages/web-ui/src/gen`
  TypeScript; this lane is constrained to stage no generated artifact, so the
  sidecar + tracing record is what landed. The `token_env` name-only rule and
  the admin-scope boundary are untouched.
- Gate: `cargo test --locked -p honkbox-server --no-default-features --test
  downloads bearer` EXIT 0 (see `.tmp/cargo-download-redirect-2026-12-13.log`).
