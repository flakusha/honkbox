<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Civitai download dogfood

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P3
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: one deliberately chosen safe public Civitai asset is downloaded through the supervisor via `POST /v1/downloads` (provider `civitai`), reaches a terminal verified state with the expected digest/size, is re-discoverable via `GET /v1/models`, and the evidence plus an explicit adapter decision (dogfood-only, full adapter, or stay excluded in v1) is recorded.
Verification: `cargo test --locked -p honkbox-server --test downloads`; live server `POST /v1/downloads` with `{"provider":"civitai", ...}` for the chosen asset, poll `GET /v1/downloads/{id}`, `GET /v1/models`; `bun run test:server`.
Links: `.tmp/intercom/FIXED-xdg-model-dogfood-2026-12-15.md`, `.tmp/intercom/FIXED-dogfood-hf-2026-12-16.md`, `.tmp/intercom/BLOCKED-dogfood-user-tokens-2026-12-14.md` (stale), `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md` (P7), `crates/server/src/downloads/adapters.rs`, `crates/server/src/routes/downloads.rs`, `crates/server/src/downloads/manager.rs`, `FEAT-remote-model-catalog-search.md` (Civitai excluded in v1), `TASK-download-job-state-ux-enrichment.md` (Civitai identity references)
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 26, rank 5)
Resources: `CIVITAI_TOKEN` present in `<data_dir>/honkbox.env` (already verifies OK; value never read/printed); one small public asset; no CI network.

## Context

- `HF_TOKEN` and `CIVITAI_TOKEN` both verify OK in the data-dir env file, and a real HF download has completed verified. The older `BLOCKED-dogfood-user-tokens` doc is stale.
- The Civitai token has never been exercised against an actual asset; no safe small public asset has been chosen, and the v1 remote catalog explicitly excludes Civitai.
- The download supervisor already has provider plumbing (`adapters.rs`) and bears the credential; this is a dogfood of that path, not a new catalog adapter.

## Scope

- Deliberately choose one small, public, safe asset (no guessing or brute force; record why it is safe and its metadata/digest source). Operator approval if there is any policy doubt.
- Enqueue through the supervisor with provider `civitai`, poll to terminal state, and verify size/digest on disk.
- Confirm the landed file is discovered by the registry.
- Record evidence in `.tmp/intercom/FIXED-dogfood-civitai-<date>.md` (no token values) and state the adapter decision with its rationale.
- Do not implement a Civitai catalog adapter here; if dogfood exposes a provider bug, link or file it.

## Acceptance criteria

- [ ] Asset chosen with documented safety/license reasoning and expected size/digest.
- [ ] `POST /v1/downloads` provider `civitai` reaches done/verified through the supervisor.
- [ ] On-disk size/digest match the source metadata.
- [ ] `GET /v1/models` re-discovers the artifact.
- [ ] Evidence filed and an explicit v1 adapter decision recorded.
- [ ] No token value appears in logs, evidence, or commits.

## Non-goals

- Full Civitai catalog search/browse adapter.
- Multi-asset or NSFW asset handling; HTML scraping.


git issue: 385a09f
