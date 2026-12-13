<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: Managed Hugging Face download cannot follow the Hub's own `/resolve` redirect

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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

- [ ] A `TcpListener` fixture answering `302` + `Location` on `/resolve/…` completes a managed download end to end in `crates/server/tests/downloads.rs`.
- [ ] The resolved host is re-validated by `is_public_address` **before** any byte is fetched, and a fixture whose `Location` points at `127.0.0.1` is refused with a named code.
- [ ] The resolved URL's `X-Linked-ETag` is persisted in the `.part.meta.json` sidecar and a mismatch fails.
- [ ] A `302` no longer yields failure class `NetworkTransient`.
- [ ] The tree path (`staged_tree.rs:294-301`) passes the same fixture per component.
- [ ] Live-Hub behaviour is **not** asserted in CI: the ticket names the one-off measurement (download one real LFS/Xet file against the Hub and record the redirect chain and validator) instead of claiming it.

## Non-goals

- No general redirect-following policy, no mirror or base-URL override (OD-04), no Civitai, no second downloader.
