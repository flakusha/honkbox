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

- [x] Asset chosen with documented safety/license reasoning and expected size/digest.
- [x] `POST /v1/downloads` (direct provider, Civitai URL + `token_env`) reaches done/verified through the supervisor.
- [x] On-disk size/digest match the source metadata.
- [ ] `GET /v1/models` re-discovers the artifact (blocked: extensionless local name `1242203`; discovery is extension-based).
- [x] Evidence filed and an explicit v1 adapter decision recorded.
- [x] No token value appears in logs, evidence, or commits.

## Non-goals

- Full Civitai catalog search/browse adapter.
- Multi-asset or NSFW asset handling; HTML scraping.

## Dogfood result 2026-12-16 (root-caused, fixed, retried)

Chosen asset: Civitai model 2654852, fileId 1147529 (`Dramatic Lighting Slider`, LoRA, base SDXL 1.0, public, non-NSFW). Civitai file metadata: SHA256 `cad8e9106645a7b5f68dd88acd13658c0cd74de5c1c22751941c444b6a3670ad`, 8119072 bytes.

Root cause of the earlier 401: `crates/server/src/downloads/staged_tree.rs::component_url` rebuilt every staged component's URL as `{hf_resolve_base}/{last segment of state_source}/resolve/{rev}/{rel}`, ignoring the plan's provider and `job.url`. Every download with `destination_root`/`path` (staged) therefore fetched `huggingface.co/...` instead of the requested URL, and the HF 401 surfaced as the download error. Fixed: direct plans (and single-file HF `/resolve/` plans) use `job.url`; only multi-file repo trees build per-component URLs. Regression test `staged_direct_download_fetches_the_request_url` in `crates/server/tests/downloads.rs` (the fixture HF base points at the same mock server, so a wrong URL gets 401 without live network).

Validation with the fixed binary (`/tmp/cargo-honkbox/debug/honkbox`, scratch data dir):
- `cargo test --locked -p honkbox-server --test downloads` → 540 passed, 1 ignored.
- Public direct URL `https://raw.githubusercontent.com/octocat/Hello-World/master/README` + `destination_root` → `done`, 13 bytes.
- Civitai URL + `"token_env":"CIVITAI_TOKEN"` + expected digest → `done`, 8119072 bytes, `verification_state: verified`, `auth_dropped: cross_host_redirect` (the token is not sent to the CDN). No token value printed.
- On disk: sha256 `cad8e9106645a7b5f68dd88acd13658c0cd74de5c1c22751941c444b6a3670ad`, 8119072 bytes.
- `GET /v1/models` does NOT list the artifact: the local name is the URL's last segment (`1242203`, no extension) and discovery is extension-based. The extensionless public README is likewise not discovered. Follow-up: derive the local name/extension from `Content-Disposition`/`Content-Type`, or let the request name the file.

There is no `civitai` provider in the API (400 `unknown variant civitai`, expected `hf`/`direct`/`llama_server`/`comfyui_node`), so the acceptance wording "provider civitai" is stale; the dogfood used provider `direct`.

Adapter decision: dogfood-only via the direct provider for now. A full Civitai catalog adapter stays out of v1 (search/browse, NSFW policy and metadata mapping are separate work); the direct URL + `token_env` path is sufficient for operator-driven downloads.

No token value appears in this record.


git issue: 385a09f
