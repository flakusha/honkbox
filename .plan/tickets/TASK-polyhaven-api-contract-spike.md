<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Poly Haven API contract spike (digest algorithm, Range, redirect, ToS header)

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P3
Epic: epic-blender-assets
Owner: unassigned
Acceptance: one recorded HTTP measurement answers whether Poly Haven's published md5 matches the bytes served, whether `Range` returns 206, whether the CDN redirects, and which `User-Agent`/`Referer` the API requires — with no product code change.
Verification: manual one-off measurement recorded in `## Outcome`; no CI gate, no live call in any test
Links: `.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md` (§2.1, §2.4, §4 rank 1, §5), `.tmp/intercom/PLAN-worktree-ticket-filing-2026-12-13.md` (§3, OD-34/OD-36/OD-38), `.plan/tickets/FEAT-polyhaven-cc0-seed-library.md` (done), `.plan/tickets/TASK-cc0-pack-fetch.md` (done)
Resources: ~20 public asset ids; no API key (the public API needs none); no token in the repo

## Context

`[FACT]` Two **done** tickets already fetch Poly Haven assets by pinned URL with recorded sha256, so an adapter
is only worth filing if it beats that path. `[FACT]` The API ToS requires a unique `Referer`/user-agent per call
(§2.4) and a visible credit when the live API surfaces content in the product (§2.5); both are product
obligations, not asset licences. `[UNKNOWN]` Rate limits, `Range` behaviour and redirect behaviour are unmeasured.

## Change

- Fetch `api.polyhaven.com/info/{id}` and `/files/{id}` for ~20 assets.
- Record: does the published md5 match the bytes served; does `Range: bytes=0-1023` return 206; does the CDN
  redirect; which `User-Agent`/`Referer` the API accepts.
- No product code, no new provider variant, no `DownloadKind` change.

## Acceptance criteria

- [ ] The md5-versus-bytes result is recorded for every asset fetched, including any mismatch.
- [ ] The `Range` → 206 result and the redirect chain are recorded.
- [ ] The required `User-Agent`/`Referer` behaviour is recorded against ToS §2.4.
- [ ] The ticket states whether an adapter would beat the existing curated-pack path, with the reason.
- [ ] No product code, provider variant or `DownloadKind` arm is added by this ticket.

## Non-goals

- No adapter, no `asset` modality (OD-34), no visible-credit UI (OD-36), no live call in CI.

## Outcome

(not run — this ticket is a measurement to be performed; record the observed values here)
