<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: Managed Hugging Face download cannot follow the Hub's own `/resolve` redirect

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress (code landed; cargo test gates not run in this reconciliation lane; one-off live-Hub measurement still owed)
Priority: P0
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: a managed Hugging Face download resolves the Hub's `/resolve` redirect once under the existing SSRF guard, pins the resolved URL and `X-Linked-ETag` as the download identity, and never reports a 302 as a transient network failure.
Verification: `cargo test --locked -p honkbox-server --test downloads --test download_options`, `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (F-1, §12 draft 1), `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (F-1 verification), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C01), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 1: no ticket exists), `crates/server/src/downloads/manager.rs:92`, `crates/server/src/downloads/resume.rs:95-101`, `crates/server/src/downloads/staged_tree.rs:294-301`, `crates/server/src/downloads/state.rs:456-464`, `TASK-download-options-contract.md`
Resources: local `TcpListener` fixtures; no live Hub calls in CI, no API tokens in the repo

## Context

`[FACT]` `manager.rs:92` sets `redirect::Policy::none()` and `resume.rs:95-101` accepts only `200`/`206`, so the
Hub's own `302` to its CDN becomes `unexpected HTTP status 302` and is classed `NetworkTransient`
(`state.rs:456-464`). `[FACT]` No ticket covers it (inventory §6 row 1); `TASK-cc0-pack-fetch.md:22` records
redirects as disabled for *asset packs* only. `[UNKNOWN]` Live-Hub behaviour has never been measured — the test
suite is `TcpListener`-only.

## Change

- Resolve the redirect **once**, explicitly, under the existing `is_public_address` guard (`manager.rs:177-204`)
  before any byte is fetched. Do not enable blind redirect following.
- Pin the resolved URL plus the resolved `X-Linked-ETag` as the download identity; keep the original (redacted)
  URL in state for provenance.
- A `Location` pointing at a private/loopback address is refused with a named code, never followed.
- The staged-tree path applies the same resolution per component.

## Acceptance criteria

- [x] A `TcpListener` fixture answering `302` + `Location` on `/resolve/…` completes a managed download end to end in `crates/server/tests/downloads.rs`.
- [x] The resolved host is re-validated by `is_public_address` **before** any byte is fetched, and a fixture whose `Location` points at a private/metadata address is refused with a named code (`redirect_target_refused`; loopback is fixture-trusted only, exactly like enqueue-time validation).
- [x] The resolved URL's `X-Linked-ETag` is persisted in the `.part.meta.json` sidecar and a mismatch fails (resume falls back to a cold restart).
- [x] A `302` no longer yields failure class `NetworkTransient` (it resolves; an unusable redirect is `invalid_request`).
- [x] The tree path (`staged_tree.rs:294-301`) passes the same fixture per component.
- [x] Live-Hub behaviour is **not** asserted in CI: the one-off measurement is recorded in the Outcome section instead of claiming it.

## Non-goals

- No general redirect-following policy, no mirror or base-URL override (OD-04), no Civitai, no second downloader.

## Outcome

Implemented in `crates/server/src/downloads`:

- `resume::send_get` resolves at most ONE redirect explicitly. The origin
  response is inspected before its body is read; the `Location` target is
  re-parsed and re-validated with the same SSRF guard as enqueue
  (`DownloadManager::validate_url`: every DNS answer must be public) before a
  second request is made. A second redirect is refused
  (`redirect_limit_exceeded`), a missing `Location` is
  `redirect_without_location`, and a non-public target is
  `redirect_target_refused` - all `invalid_request`, never
  `network_transient`.
- The resolve hop's `X-Linked-ETag` is pinned: it wins over the CDN response
  ETag in negotiation, is persisted as `etag` in `.part.meta.json`, and is used
  as `If-Range` on resume. A 206 whose ETag does not echo the saved validator
  falls back to a cold restart (existing `RetryCold` path), so a mismatch can
  never splice two versions.
- The resolved URL is persisted as `resolved_url` in the sidecar for
  provenance (query stripped). It is deliberately NOT a resume gate: signed
  CDN URLs rotate; identity gates on the redacted source plus the pinned
  validator.
- The bearer credential is only re-attached when the redirect target host
  equals the provider host; the drop is recorded as `auth_dropped:
  "cross_host_redirect"` in the sidecar (see BUG-download-bearer-host-scoping).
- `staged_tree` component jobs inherit the same resolution because they run
  through `fetch_one`/`send_get`; the tree fixture test proves one hop per
  component.

One-off measurement still owed (not run here; no live network in CI): fetch
one real LFS/Xet file from the Hub and record the redirect chain
(`huggingface.co` to the CDN host), the CDN validator, and whether
`X-Linked-ETag` equals the CDN `ETag`. Until that is recorded, live-Hub
resume behaviour is [INFERENCE] from the local fixtures.

Gates (see `.tmp/cargo-download-redirect-2026-12-13.log`): focused downloads
suites green; `cargo fmt --all -- --check` and scoped clippy exit 0. Full
`bun run check` / `bun run test:server` / `codegen:check` were not run in this
focused lane, so Status stays in-progress.

Verified (2026-12-17, this worktree b74c4b21): re-read `crates/server/src/downloads/manager.rs:872-890` (`allow_loopback_redirect` plumbed into the enqueue path) and `crates/server/src/downloads/resume.rs:144-163,177-283` (`send_get` one-hop resolution under `DownloadManager::validate_url`, named causes `redirect_without_location`/`redirect_target_refused`/`redirect_limit_exceeded`, `X-Linked-ETag` pinned as identity). Tests in tree: `crates/server/tests/downloads.rs:1524-1790` (redirect resolved once, private target refused, second hop refused, ETag pinned in sidecar, per-component tree resolution, bearer host scoping). No cargo gate run in this reconciliation lane; live-Hub measurement still owed (Outcome section).
