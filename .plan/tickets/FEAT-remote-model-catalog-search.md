# FEAT: read-only remote model catalog search adapter

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-model-discovery
Owner: catalog-search (epic-model-discovery)
Acceptance: honkbox can query a normalized read-only remote model catalog (HF first) for discovery/search and hand a selected artifact off to the existing managed download flow, without scraping undocumented endpoints, without background crawling by default, and without claiming provider coverage beyond the implemented adapter.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`, `TASK-download-options-contract.md`, `FEAT-download-provider-adapters.md`, `TASK-model-provenance-contract.md`, `crates/server/src/downloads.rs`, `crates/server/src/routes/catalog.rs`, `crates/server/src/routes/downloads.rs`
Resources: fake provider HTTP fixtures recorded locally; no live Hugging Face/Civitai calls in CI, no API tokens in repo

## Gates owed

Director-review round (2026-12-11) observed green in this worktree, one gate at a time:

- `cargo test --locked -p honkbox-server --bin honkbox model_catalog` — **EXIT 0, 9 passed / 0 failed** (after the approved single `cargo clean` for a zram ENOSPC on the shared dir; rerun once post-clean, passed).
- `cargo clippy --locked -p honkbox-server --bin honkbox -- -D warnings` — **EXIT 0** after fixing all 5 findings in the new module (dead Tag field, unused handoff helper marked reference-only, useless u32 conversion, redundant closure, truncation-safe hex digit parse). Remaining warnings are pre-existing/environmental (vendored bindgen transmutes, llama-cpp fn-pointer comparison, unused workspace dep `honkbox-ash-backend`).
  (Superseded 2026-12-13: the unused `honkbox-ash-backend` workspace dep was removed 2026-12-12 in 0e4f9078 — root `Cargo.toml` carries no such entry; the 2026-12-11 warning list above is a dated observation.)
- `cargo fmt -p honkbox-server -- --check` — EXIT 0.

Scoped `cargo clippy -p honkbox-api-types` — resolved (2026-12-13, closeout lane): EXIT 0 (`cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings`, worktree off master `8c2efbe5`; only ts-rs serde-attribute parse notes, one pre-existing `cargo::unused_dependencies` warning on `salvo`, no clippy findings).

`bun run test:server` — attempted 2026-12-13 (closeout lane, worktree off master `8c2efbe5`), NOT passed: three environment failures, no test assertion ran. Run 1 failed in `whisper-rs-sys` bindgen (lane env bug: LIBCLANG_PATH pointed at the clang bin dir, not lib64). Run 2 (correct `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`) compiled all ~629 crates over ~31 min, then failed at link: `collect2: fatal error: ld terminated with signal 7 [Bus error]` while linking test `health` (zram-backed target dir; same env-class failure as the recorded ci-enospc receipt). Run 3 then failed rebuilding `llama-cpp-sys-4` (`llama-ext.h not found`) because a concurrent lane cleanup removed the shared build dirs mid-flight. Re-attempt owed with a stable disk-backed target dir.

`bun run check` — not re-run by this lane (workspace-wide gate, out of lane scope per lane rules); last recorded EXIT 0 on this same master `8c2efbe5` by the confirm-gates lane (2026-12-13: all 14 stages individually and the full `bun run check` EXIT 0), which also covers `bun run codegen:check`.

Codegen artifacts observed (2026-12-12): the api-types DTOs (`api/catalog_search.rs` + `Capabilities.model_catalog_search`) are already present in the tracked generated files (`packages/web-ui/src/gen/api-types.ts:2629,2737,2761,2989`; `gen/openapi.json:2980,3044` carries both routes), so `bun run codegen` is no longer owed. `bun run codegen:check` recorded **EXIT 0** on 2026-12-13 (next-lane-b run; re-confirmed EXIT 0 during the exec-sequence step-1 landing).

Route mounting: the two `GET /v1/model-catalog/*` routes are registered in `salvo_routes/models_runtime.rs::router()` (mounted via `salvo_app.rs`) and listed in `routes/openapi.rs` `paths(...)` for the codegen-openapi-check coverage gate; no router-level test drives them yet (matches sibling convention) — the adapter handlers they call are covered by the fixture tests in `routes/model_catalog_search/tests.rs`.


## Verified (2026-12-13)

Closeout lane (branch docs/catalog-search-closeout-2026-12-13, worktree off master `8c2efbe5`; vendor sync applied, LLVM 23.1.6 on PATH, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):

- `cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` — **EXIT 0** (1m44s; ts-rs attribute notes + pre-existing unused-dep manifest warning only).
- `cargo test --locked -p honkbox-server` — **EXIT 101, environment**: compile of ~629 crates succeeded over ~31 min, link of test binary `health` died with `collect2: fatal error: ld terminated with signal 7 [Bus error]` (zram-backed target dir; matches the ci-enospc receipt class); an immediate retry hit `llama-ext.h not found` after a concurrent lane cleanup removed the shared build dirs mid-run. No test binary ever ran. **Re-attempt owed.**
- `bun install --frozen-lockfile` + `bun scripts/vendor-patches.ts sync` — EXIT 0 (12 patches).
- `bun run codegen:check` — not re-run here; recorded **EXIT 0** on 2026-12-13 (next-lane-b + exec-sequence step-1 landings, same master lineage) and covered by the confirm-gates lane full `bun run check` **EXIT 0** on master `8c2efbe5` (2026-12-13).

B6 closeout attempt (2026-12-14): `bun run test:server` EXIT 101 — bin suite green (537 passed incl. `model_catalog_search` tests) but deterministic assertion failure in unrelated `cache_unknown_identity` binary (`lora_digest_changes_and_missing_adapter_bypass` 501 vs 200, ×2; owning ticket TASK-cache-unknown-identity-miss); `bun run check` EXIT 0. Status stays `in-progress` solely because the `bun run test:server` re-attempt on a stable disk-backed target dir is still owed; all five acceptance boxes are met by the landed code and recorded green gates.
B6 closeout (2026-12-17): `bun run test:server` EXIT 0 (504 s, every test binary 0 failed) with the queue/idol shared-gate fix in the tree; log `.tmp/b6-test-server-2026-12-17k.log`. Re-attempt delivered; status flipped to done.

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
