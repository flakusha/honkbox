<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: ModelScope contract spike (published sha256 vs local sha256, redirect chain)

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P3
Epic: epic-model-discovery
Owner: unassigned
Acceptance: one recorded HTTP measurement answers whether ModelScope's published per-file `Sha256` matches a locally computed sha256 byte-for-byte, and what the redirect chain to its CDN looks like — with no product code change.
Verification: manual one-off measurement recorded in `## Outcome`; no CI gate, no live call in any test
Links: `.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md` (§1.1, §1.4, §1.5, §4 rank 3), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§3 area-B gap names ModelScope; no ticket), `.tmp/intercom/PLAN-worktree-ticket-filing-2026-12-13.md` (§3, OD-38)
Resources: 3 public repositories including one LFS-backed; anonymous reads only, no token in the repo

## Context

`[FACT]` ModelScope's `repo/files` endpoint returns per-file `Sha256`, `Size`, `IsLFS` and the repo commit sha,
and its docs describe git + git-lfs clone with `GIT_LFS_SKIP_SMUDGE=1`. `[INFERENCE]` It is the closest HF-shaped
API outside HF, which is why a published-digest match is the decisive question. `[UNKNOWN]` Rate limits, `Range`
support and region liveness are unmeasured.

## Change

- Fetch `repo/files` for 3 repositories, including one LFS-backed.
- Compare the returned `Sha256` against a locally computed sha256 of one file.
- Record the redirect chain to the CDN.
- No product code, no new provider variant.

## Acceptance criteria

- [ ] The published-versus-local sha256 comparison is recorded for at least one file, including any mismatch.
- [ ] The redirect chain to the CDN is recorded.
- [ ] The per-file `Size`/`IsLFS`/commit-sha fields are recorded as observed, not as documented.
- [ ] The ticket states whether ModelScope can satisfy a digest-mandatory download path.
- [ ] No product code or provider variant is added by this ticket.

## Non-goals

- No adapter, no `modelscope` Python SDK or CLI dependency, no token in the repo, no live call in CI.

## Outcome

(not run — this ticket is a measurement to be performed; record the observed values here)
