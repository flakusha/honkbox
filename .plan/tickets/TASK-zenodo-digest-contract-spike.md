<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Zenodo digest contract spike (md5-only checksum, Range on `/content`)

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P3
Epic: epic-model-discovery
Owner: unassigned
Acceptance: one recorded HTTP measurement answers whether `md5:` is the only checksum Zenodo publishes, what a `Range` request does on a file's `/content` link, and whether the published rate limits are enforced as documented — with no product code change.
Verification: manual one-off measurement recorded in `## Outcome`; no CI gate, no live call in any test
Links: `.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md` (§1.1, §1.5, §4 rank 4, §5), `.tmp/intercom/PLAN-worktree-ticket-filing-2026-12-13.md` (§3, OD-35/OD-38), `crates/server/src/model_formats/common.rs`
Resources: one public model-weights record; anonymous reads only

## Context

`[FACT]` Zenodo publishes `files[].checksum = "md5:<hex>"` and is the only surveyed platform whose documentation
describes request rate limits. The documented limits are recorded in this ticket as **documented values to be
measured**, never as observed behaviour: the platform documents per-tier request limits and this spike records
what the endpoint actually returns.
`[FACT]` honkbox's artifact digest vocabulary is sha256/sha512, so md5 sits below it. `[UNKNOWN]` Whether a third
algorithm or a local sha256 re-hash is the right answer is OD-35/OD-09.

## Change

- Fetch one model-weights record and its `links.files`.
- Record whether `md5:` is the only checksum, and what a `Range` request does on `/files/.../content`.
- Record the `X-RateLimit-*` headers actually returned.
- No product code, no new digest algorithm, no new provider variant.

## Acceptance criteria

- [ ] The checksum fields actually present in the payload are recorded, not the documented ones.
- [ ] The `Range` behaviour on `/content` is recorded.
- [ ] The returned `X-RateLimit-Limit/Remaining/Reset` headers are recorded against the limit headers the endpoint actually returns; any documented limit is listed separately as documented, not as observed.
- [ ] The ticket states whether md5 is acceptable as a **published** digest versus a locally **verified** one, and names OD-35/OD-09 as the decision.
- [ ] No product code, digest algorithm or provider variant is added by this ticket.

## Non-goals

- No adapter, no md5 arm in the digest vocabulary, no token in the repo, no live call in CI.

## Outcome

(not run — this ticket is a measurement to be performed; record the observed values here)
