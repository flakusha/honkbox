<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: `Authorization` is forwarded to a redirect host that is not the provider

<!-- markdownlint-disable MD013 MD034 -->

Status: done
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
- [x] The download state records that the header was dropped, with a named reason (sidecar + tracing + the additive HTTP DTO `auth_dropped`).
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
- The reason is now also on the wire: `DownloadState.auth_dropped` is an
  additive `Option<String>` (serde `default` + `skip_serializing_if`, ts-rs +
  utoipa derive), populated from the sidecar value carried into the in-memory
  entry and from each attempt's resolve hop; `packages/web-ui/src/gen/
  api-types.ts` is regenerated, never hand-edited. The `token_env` name-only rule
  and the admin-scope boundary are untouched.

## Verified (2026-12-14, no-build UI slice)

- Web UI binding landed: the downloads panel enrichment line now surfaces
  `DownloadState.auth_dropped` (e.g. `cross_host_redirect`) and the download
  form offers every `DownloadKind` including `upscaler`
  (`packages/web-ui/src/downloads.ts`); `packages/web-ui/src/downloads.test.ts`
  pins both bindings (3 pass / 0 fail).
- Gates this slice: `bun run typecheck`, `bun run lint`, `bun run lint:padding`,
  `bun run format`, `bun test --isolate packages/web-ui` (153 pass / 0 fail),
  `bun run size` (report-only, pre-existing over-budget files unchanged) — all
  EXIT 0 in feat/downloads-auth-dropped-ui-2026-12-14.
- Code-side gates were run by the auth-drop-dto lane (see Outcome; log
  `.tmp/cargo-auth-drop-dto-2026-12-13.log` in the fix/next-items-2 worktree),
  not re-run here (operator ordered no builds).
- Gates (this lane): `cargo test --locked -p honkbox-server --no-default-features
  --bin honkbox` EXIT 0 (535 passed / 0 failed / 5 ignored);
  `cargo test --locked -p honkbox-server --no-default-features --test downloads
  bearer` EXIT 0 (4 passed / 0 failed / 509 filtered);
  `cargo test --locked -p honkbox-api-types` EXIT 0 (55 passed / 0 failed);
  scoped clippy and `cargo fmt --all -- --check` EXIT 0. See
  `.tmp/cargo-auth-drop-dto-2026-12-13.log` (in the worktree).
