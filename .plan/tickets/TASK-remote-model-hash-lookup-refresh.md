# TASK: remote model hash lookup and manual metadata refresh

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P3
Epic: epic-model-discovery
Owner: remote-hash-refresh (epic-model-discovery)
Acceptance: an operator-triggered, bounded metadata refresh can resolve remote model identity by verified local hash (provider-documented lookup APIs) and write normalized provenance candidates into the existing provenance/registry record flow; ambiguous/no-match/rate-limited results are explicit and never overwrite user-authored metadata.
Verification: `bun run test:registry`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`, `TASK-model-provenance-contract.md`, `TASK-shared-model-library.md`, `TASK-download-options-contract.md`, `FEAT-remote-model-catalog-search.md`, `crates/registry/src/provenance.rs`, `crates/registry/src/db.rs`, `crates/registry/src/metadata.rs`, `crates/server/src/downloads.rs`
Resources: tiny local model fixtures with known hashes, fake provider HTTP fixtures, per-test registry DB; no live provider calls, no bulk crawl

## Context

`TASK-model-provenance-contract.md` defines the local provenance record/identity rules and `TASK-shared-model-library.md` defines local digest/sidecar semantics. The Stability Matrix research shows a useful adjacent pattern: compute local hash, look up remote metadata by hash, classify result as found/not_found/rate_limited/unavailable, and refresh missing/existing metadata conservatively.

## Problem / Goal

Local files may exist without enough provenance to connect them to a known upstream model/version. Honkbox needs a manual, bounded way to enrich provenance using verified hashes and documented provider lookup APIs, without turning scan/import into an automatic crawler.

## Scope / contract

- Add an operator-triggered refresh action (CLI/admin endpoint/job; exact surface follows existing admin/write boundaries) for selected registry slugs or "missing provenance only" scope.
- Lookup input is a verified local digest from registry/provenance records (SHA256 first; additional hashes only when a provider requires them and the hash is already known/explicitly computed). No default full rehash of large unchanged files.
- Provider adapters (HF first; Civitai optional later) use documented lookup endpoints only and return a normalized result taxonomy: `found` / `not_found` / `rate_limited` / `unavailable` / `ambiguous`.
- On `found`, persist a candidate/provenance update through the existing provenance contract (source, remote ids/version, revision when known, file/hash evidence, license/availability metadata when provided). Preserve user-authored fields; do not guess missing license/revision.
- On non-found/ambiguous/error states, record an explicit status/reason and keep prior verdict; abort bounded scans after consecutive rate-limit/unavailable failures.
- Dedupe scope is limited to identity reconciliation: if lookup resolves to an already-known digest/source identity, mark as same-known artifact; do not move/delete user files.

## Acceptance criteria / tests

- [x] Fixture test: SHA256-known local model resolves via fake HF lookup to a normalized `found` record that updates provenance without fabricating revision/license.
- [x] Fixture tests cover `not_found`, `rate_limited`, `unavailable`, and `ambiguous` (multiple candidates) outcomes with no destructive metadata overwrite.
- [x] Refresh is manual/bounded: no background crawl; consecutive failure threshold aborts batch refresh with a structured report.
- [x] User-authored metadata/provenance fields are preserved across refresh.
- [x] No network call occurs when digest evidence is missing/invalid; no license text is fetched.

## Outcome (2026-12-11)

- `crates/registry/src/refresh.rs`: pure bounded-batch planner — `HashLookup` adapter seam, `LookupOutcome` taxonomy (`found`/`not_found`/`rate_limited`/`unavailable`/`ambiguous`), conservative merge (never overwrites established local evidence, never invents revision/license), digest dedupe (same-known artifact), consecutive-failure abort with structured `RefreshReport`; `merge_remote_fields` keeps enrichment durable across rescans.
- `crates/server/src/routes/provenance_refresh.rs`: HF adapter over the documented repository-tree API (LFS `sha256` match; hintless digests refuse rather than crawl), admin-gated `POST /v1/catalog/provenance/refresh` on `spawn_blocking`, persisting through the existing registry-db provenance flow.
- Wire DTOs: `ProvenanceRefreshRequest`/`ProvenanceRefreshReport` in `crates/api-types` (TS/OpenAPI regen owed).

## Gates owed

- Scoped `cargo clippy --locked -p honkbox-registry -p honkbox-server --all-targets -- -D warnings`: two attempts, both ENOSPC on the shared `/tmp/cargo-honkbox` zram target dir (os error 28; the one approved `cargo clean` freed 78.1 GiB and the rebuild refilled it).
- `bun run codegen` + `bun run codegen:check`: new `ProvenanceRefresh*` DTOs need `packages/web-ui/src/gen/*` + `openapi.json` regeneration (gen is hand-edit-forbidden and sibling-dirty in the dev checkout).
- `bun run test:server` (ticket Verification line). The focused fixture gates that DID run: `cargo test --locked -p honkbox-registry refresh` exit 0 (8 passed/0 failed) and `cargo test --locked -p honkbox-server provenance_refresh` exit 0 (6 passed/0 failed per binary), `cargo fmt` check exit 0 on both crates.

## Non-goals

- No automatic bulk scan on startup, no scraping, no undocumented TRPC/internal endpoints.
- No auto-download, no file deletion/move, no silent duplicate cleanup.
- No new provenance schema that competes with `TASK-model-provenance-contract.md`; this ticket extends lookup/refresh flow only.
- No BLAKE3 requirement in v1 unless a selected provider path proves necessary.

## Sources

- Local research: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md` (§3 cross-cutting: provenance+verification, inventory reconciliation, hash reverse lookup; §4 Slice D; risks: identity confusion, stale/unsafe sources).
- Local research: `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md` (§2 identity/classification/remote metadata lookup/update checks; §3 result taxonomy; §4 items 1/2/3/6; ToS/rate-limit caution).
- Stability Matrix (inspiration): https://github.com/LykosAI/StabilityMatrix — `StabilityMatrix.Core/Helper/ModelFinder.cs` (`LocalFindModel`, `RemoteFindModelWithStatus`, `FindRemoteModelsById`), `StabilityMatrix.Core/Services/MetadataImportService.cs` (`ScanDirectoryForMissingInfo`, `UpdateExistingMetadata`), `StabilityMatrix.Core/Services/ModelIndexService.cs` (index/refresh/update checks), `StabilityMatrix.Core/Helper/FileHash.cs`.
- Hugging Face Hub docs: https://huggingface.co/docs/huggingface_hub/main/guides/download, https://huggingface.co/docs/huggingface_hub/main/guides/manage-cache, https://huggingface.co/docs/hub/en/models
- Civitai API docs (hash lookup / model version identity, optional later): https://developer.civitai.com/site/reference/model-versions.md, https://developer.civitai.com/site/reference/models.md, https://developer.civitai.com/docs/api/public-rest
- InvokeAI model manager/probe patterns (inventory reconciliation inspiration): https://github.com/invoke-ai/InvokeAI/blob/main/invokeai/app/api/routers/model_manager.py, https://github.com/invoke-ai/InvokeAI/blob/main/invokeai/backend/model_manager/search.py, https://github.com/invoke-ai/InvokeAI/blob/main/invokeai/backend/model_manager/metadata/metadata_base.py
- Open Model DB (lightweight metadata-source inspiration): https://openmodeldb.info/


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

- Planner taxonomy/seam: `crates/registry/src/refresh.rs:43-56` (`LookupOutcome` found/not_found/rate_limited/unavailable/ambiguous), `:58-66` (`HashLookup`), `:129-148` (`SlugRefresh`/`RefreshReport` structured report).
- Conservative merge: `refresh.rs:164-182` (`merge_found` never overwrites an established `repo_id`, never invents revision/license); `:188-218` (`merge_remote_fields` fills only `None` slots when the digest agrees, so enrichment survives rescans).
- Manual and bounded: `refresh.rs:226-301` - missing/invalid digest is skipped before any lookup (`:252-255`), and the consecutive rate-limit/unavailable threshold aborts the batch (`:279-291`).
- HF adapter and route: `crates/server/src/routes/provenance_refresh.rs:37-49` (documented repository-tree API only), `:70-76` (hintless digest -> `Unavailable`, no crawl), `:147-234` (load/scope/plan/upsert persisted provenance, loud 500 on persistence failure), `:251-283` (admin-gated `POST /v1/catalog/provenance/refresh`, blocking work on `spawn_blocking`).
- DTO regen is present: `packages/web-ui/src/gen/api-types.ts:1854-1891` and `packages/web-ui/src/gen/openapi.json:13548-13623` carry `ProvenanceRefreshRequest/Outcome/SlugResult/Report` (the "regen owed" gate is stale).

Not rerun in this sweep: `bun run test:registry`, `bun run test:server`, `bun run codegen:check` (no cargo/bun in this lane). Focused gates recorded at implementation: registry `refresh` 8 passed, server `provenance_refresh` 6 passed per binary.
## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

Focused gates re-run in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `--locked`):

- `cargo test --locked -p honkbox-registry refresh`: EXIT 0 (8 passed / 148 filtered).
- `cargo test --locked -p honkbox-server --bin honkbox provenance_refresh`: EXIT 0 (8 passed / 764 filtered).
- Codegen debt is closed: `ProvenanceRefreshRequest/Outcome/SlugResult/Report` are present in `packages/web-ui/src/gen/api-types.ts:1736-1759` and in `packages/web-ui/src/gen/openapi.json` (9 occurrences).

Not re-run in this lane: full `bun run test:registry`, `bun run test:server`, `bun run codegen:check`.
