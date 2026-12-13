<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: GitHub Releases + LFS contract spike (digest, Range, batch auth)

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P3
Epic: epic-model-discovery
Owner: unassigned
Acceptance: one recorded HTTP measurement answers digest coverage on real release assets, `Range` support on `browser_download_url` and on an LFS batch `href`, and whether the LFS batch needs auth for public repositories — with no product code change.
Verification: manual one-off measurement recorded in `## Outcome`; no CI gate, no live call in any test
Links: `.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md` (§1.1, §1.5, §4 rank 2), `.tmp/intercom/PLAN-worktree-ticket-filing-2026-12-13.md` (§3, OD-38), `crates/server/src/downloads/adapters.rs`
Resources: 5 public release assets including one llama.cpp GGUF plus one LFS object; anonymous requests only

## Context

`[FACT]` Release assets carry `digest: "sha256:<hex>"` only when uploaded since 2025-03-10; older assets carry
none, and the licence lives in the repo LICENSE file rather than the API. `[UNKNOWN]` `Range` behaviour on both
URL shapes and the LFS batch auth requirement for public repos are unmeasured.

## Change

- Take 5 real release assets (including one llama.cpp GGUF) and one LFS object.
- Record: digest presence per asset; whether `Range` works on `browser_download_url` and on the LFS batch `href`;
  whether the LFS batch needs auth for a public repository.
- No product code, no new provider variant.

## Acceptance criteria

- [ ] Digest presence is recorded per asset, with the upload-date boundary observed rather than assumed.
- [ ] `Range` behaviour is recorded for both `browser_download_url` and the LFS batch `href`.
- [ ] The LFS batch auth requirement for a public repository is recorded.
- [ ] The ticket states whether the digest gap on older assets is acceptable for a `digest`-mandatory download path.
- [ ] No product code or provider variant is added by this ticket.

## Non-goals

- No adapter, no `gh`/`git lfs` dependency, no GitHub token in the repo, no live call in CI.

## Outcome

(not run — this ticket is a measurement to be performed; record the observed values here)
