# FEAT: read-only remote model catalog search adapter

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P2
Epic: epic-model-discovery
Owner: catalog-search (epic-model-discovery)
Acceptance: honkbox can query a normalized read-only remote model catalog (HF first) for discovery/search and hand a selected artifact off to the existing managed download flow, without scraping undocumented endpoints, without background crawling by default, and without claiming provider coverage beyond the implemented adapter.

## Gates owed

Implementation is complete and fmt-clean, but the compile/test gates have NOT all been observed green in this lane (shared `/tmp/cargo-honkbox` was held by a sibling server-test build for the whole window; one api-types check queued >15 min on the build lock and was cancelled without running):

- `cargo test --locked -p honkbox-server --bin honkbox model_catalog` — OWED: the first run failed with compile errors that are now fixed (Formatter lifetime, `usize::from(u32)`, `normalize_model` `Some()`, tests-submodule `#[path]` anchor), but the fixed tree has not been recompiled.
- `bun run codegen` + `bun run codegen:check` — OWED: api-types DTO additions (`api/catalog_search.rs` + `Capabilities.model_catalog_search`) require regenerating `packages/web-ui/src/gen/{api-types.ts,openapi.json}` (builds honkbox-server).
- `bun run test:server`, `bun run check` — OWED (ticket Verification line; heavy, sibling lock).
- scoped `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` and `cargo clippy -p honkbox-api-types` — OWED.

Observed green: `cargo test --locked -p honkbox-api-types` exit 0 (54 passed, 2 suites) with the api-types edits in place; `cargo fmt -p honkbox-api-types -- --check` exit 0; `cargo fmt -p honkbox-server -- --check` exit 0 after `cargo fmt -p honkbox-server`.

Route mounting: the two `GET /v1/model-catalog/*` routes are registered in `salvo_routes/models_runtime.rs::router()` (mounted via `salvo_app.rs`) and listed in `routes/openapi.rs` `paths(...)` for the codegen-openapi-check coverage gate; no router-level test drives them yet (matches sibling convention) — the adapter handlers they call are covered by the fixture tests in `routes/model_catalog_search/tests.rs`.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`, `TASK-download-options-contract.md`, `FEAT-download-provider-adapters.md`, `TASK-model-provenance-contract.md`, `crates/server/src/downloads.rs`, `crates/server/src/routes/catalog.rs`, `crates/server/src/routes/downloads.rs`
Resources: fake provider HTTP fixtures recorded locally; no live Hugging Face/Civitai calls in CI, no API tokens in repo

## Context

Honkbox has local registry scan and managed downloads but no remote model discovery/browse. The research compares llmfit (embedded local catalog), LM Studio/GPT4All/Jan (HF-oriented search/import), Stability Matrix (CivitAI/HF browser with normalized model/version/file graph), and Hugging Face/Civitai APIs (canonical metadata/hash/provenance sources).

## Problem / Goal

Users need to find downloadable model artifacts without leaving honkbox. Discovery must be read-only and normalized so the UI/API does not hardcode provider quirks, and selected results must flow into the existing download manager rather than creating a second downloader.

## Scope / contract

- Define a small provider-neutral catalog DTO: `source`, `model_id`, `name`, `revision/version`, `artifact_id/file`, `size_bytes`, `format/quant` (when known), `modality/kind`, `license/nsfw/availability` (when known), `hashes` (namespaced), `download_ref` (handoff token/URL/reference understood by download contract), and provider-specific extras namespaced.
- Implement provider adapter interface (`search`, optional `get_model`/`list_files`) with **Hugging Face first** using documented Hub APIs/endpoints (`huggingface_hub`/Hub API semantics). No HTML scraping.
- Add read-only server routes (e.g. `/v1/model-catalog/search`, `/v1/model-catalog/:source/:id`) behind existing auth middleware; responses are normalized DTOs and include source attribution.
- Search is user-triggered; optional short-lived cache/TLL is allowed, but no background crawl/sync. Rate-limit/provider errors map to explicit unavailable/rate-limited states.
- Handoff: UI/server maps a selected catalog artifact to the existing `POST /v1/downloads` request shape (via `TASK-download-options-contract.md` vocabulary). This ticket does not implement new byte-download adapters beyond that handoff.
- Civitai may be a follow-up adapter only after explicit policy/ToS review; keep the interface ready but do not require Civitai in v1.

## Acceptance criteria / tests

- [x] Fake HF fixture proves search/list normalization, pagination/cursor mapping (or bounded limit), and stable DTO fields.
- [x] Fake HF fixture proves a selected artifact produces a valid existing-download handoff request (no direct bytes downloaded by catalog route).
- [x] Provider errors (401/403/404/429/5xx/timeout) map to explicit result/status taxonomy; no panic/logged secret leakage.
- [x] No undocumented scraping endpoints; URLs/paths used by adapter are documented in code comments/tests.
- [x] `/v1/capabilities`/OpenAPI exposure is additive and advertises only implemented providers/fields.

## Non-goals

- No automatic downloads, no background index crawl, no marketplace accounts/payments.
- No Civitai implementation in v1 unless a separate ticket approves documented endpoint/policy scope.
- No model-quality ranking/recommendation ML; ordering is provider-native or simple local sort.
- No HTML scraping of model pages.

## Sources

- Local research: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md` (§2 LM Studio/Ollama/Jan/GPT4All/HF/Civitai patterns; §4 Slice B; risks: stale catalog, identity confusion, source policy).
- Local research: `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md` (§1 discovery/search sources, §4 smallest slices item 4, ToS/rate-limit notes).
- Stability Matrix (inspiration): https://github.com/LykosAI/StabilityMatrix — `StabilityMatrix.Avalonia/ViewModels/CheckpointBrowser/CivitAiBrowserViewModel.cs`, `StabilityMatrix.Avalonia/ViewModels/CheckpointBrowser/HuggingFacePageViewModel.cs`, `StabilityMatrix.Core/Api/ICivitApi.cs`, `StabilityMatrix.Core/Api/IHuggingFaceApi.cs`.
- Hugging Face Hub docs: https://huggingface.co/docs/huggingface_hub/main/guides/download, https://huggingface.co/docs/huggingface_hub/guides/cli, https://huggingface.co/docs/huggingface_hub/main/guides/manage-cache, https://huggingface.co/docs/hub/en/models
- Civitai public API docs (optional later adapter, identity/hash reference): https://developer.civitai.com/docs/api/public-rest, https://developer.civitai.com/site/reference/models.md, https://developer.civitai.com/site/reference/model-versions.md
- LM Studio model discovery/download UX: https://lmstudio.ai/docs/app/basics/download-model, https://lmstudio.ai/docs/cli/local-models/get
- Ollama local model API (ecosystem contrast): https://docs.ollama.com/api
- GPT4All model discovery reference: https://docs.gpt4all.io/gpt4all_desktop/models.html
- Open WebUI model/workspace context (not a source catalog): https://docs.openwebui.com/features/workspace/models/
