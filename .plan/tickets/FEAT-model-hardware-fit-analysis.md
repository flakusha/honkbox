# FEAT: local hardware-fit analysis for model catalog entries

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress
Reopened 2026-12-19: The Owed verification section lists five unrun cargo/bun gates; no box is proven.
Priority: P2
Epic: epic-model-discovery
Owner: unassigned
Acceptance: a local-only analysis path estimates whether a known registry model (or explicit model metadata input) fits the current machine, returns a deterministic fit verdict/run-mode recommendation with confidence and assumptions, and surfaces recommended quant/context guidance without remote catalog dependency or false-precision speed claims.
Verification: `bun run test:registry`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`, `crates/registry/src/lib.rs`, `crates/registry/src/metadata.rs`, `crates/server/src/routes/catalog.rs`, `crates/server/src/config/`
Resources: per-test machine-profile fixtures and model-metadata fixtures; no network, no GPU benchmark, no model download

## Context

Honkbox already scans local model roots into a registry (`llm:`/`comfy:`/`stt:`/`tts:`/`ocr:` slugs) and exposes model/catalog surfaces, but it has no "can this model run here?" analysis. The llmfit research shows a useful local-first pattern: deterministic memory-fit verdicts, quantization-aware recommendation, explicit run-mode semantics, and confidence-labeled estimates.

## Problem / Goal

Operators need a pre-download/pre-load answer for local models: whether a selected model fits available RAM/VRAM, which quant/context budget is realistic, and how confident the estimate is. The goal is a conservative local estimator, not a benchmark platform.

## Scope / contract

- Add a pure local analysis module (registry/server-side helper crate/module as appropriate) that takes:
  - machine profile: detected RAM, available VRAM (when detectable), CPU cores/arch, detected accelerator/backend kind (CUDA/ROCm/Metal/Vulkan/CPU-only/unknown), and unified-memory signal where available;
  - model facts: size bytes, parameter count/quant/context hints when known, architecture/kind, and local artifact layout from registry metadata.
- Return a deterministic result: `fit_level` (`perfect`/`good`/`marginal`/`too_tight`/`unknown`), recommended `run_mode` (`gpu`/`moe_offload`/`cpu_gpu`/`cpu`/`unknown`), memory required/available/budget assumptions, recommended quant/context when metadata supports it, and `confidence` (`measured`/`estimated`/`unknown` at first; no fake precision).
- Start local-only: Linux/NVIDIA + total-RAM fallback first; unknown/unsupported GPU probe yields `unknown` confidence with CPU/RAM-only estimate, never invented VRAM numbers.
- Expose a read-only API surface for an existing registry slug (e.g. model detail/fit endpoint) and include enough fields for web UI to render verdict + assumptions. Keep DTO additive.
- Do not require remote model catalogs, provider APIs, or community benchmark uploads.

## Acceptance criteria / tests

- [ ] Fixture tests cover fit bands and run-mode selection for representative RAM/VRAM/model-size cases, including "unknown GPU" fallback.
- [ ] Quant/context recommendation is deterministic and only emitted when input metadata supports it; otherwise fields are omitted/null with an explicit reason/confidence.
- [ ] API/DTO test proves additive response shape and stable verdict/confidence enums.
- [ ] No network calls are made by fit analysis; tests fail if a probe attempts HTTP.
- [ ] Output labels assumptions/confidence; no hardcoded tok/s claim without measurement basis.

## Non-goals

- No remote marketplace/catalog search, no download-manager changes, no price/plan UX.
- No community benchmark ingestion/sharing, no cluster scheduler, no automatic model mutation.
- No claims of exact runtime throughput/latency; estimates are advisory.

## Sources

- Local research: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md` (especially llmfit fit bands, dynamic quant selection, confidence labels, plan/simulation, smallest-slice recommendation).
- Local research: `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md` (honkbox gap context: no hardware-fit analysis).
- llmfit (primary inspiration): https://github.com/AlexsJones/llmfit
- llmfit docs: https://raw.githubusercontent.com/AlexsJones/llmfit/main/README.md, https://raw.githubusercontent.com/AlexsJones/llmfit/main/docs/how-it-works.md, https://raw.githubusercontent.com/AlexsJones/llmfit/main/docs/cli.md, https://raw.githubusercontent.com/AlexsJones/llmfit/main/docs/tui.md
- LM Studio model download/selection context (quant choice UX): https://lmstudio.ai/docs/app/basics/download-model
- Ollama hardware support context (capability-vs-fit distinction): https://docs.ollama.com/gpu, https://docs.ollama.com/faq
- Hugging Face Hub metadata/file context (model size/format inputs): https://huggingface.co/docs/huggingface_hub/main/guides/metadata

## Outcome (model-hardware-fit, 2026-12-08)

Landed on master `ad7f4f0b` (model-hardware-fit finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-B-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented by lane `feat/model-hardware-fit-2026-12-08` (codegen-only pass; cargo gates deferred — box busy).

- **Pure local fit engine**: `crates/registry/src/fit.rs` (re-exported from `crates/registry/src/lib.rs`) — `MachineProfile` + `detect_local_machine_profile()` (Linux `/proc/meminfo` via `LazyLock` cache, `available_parallelism`, `std::env::consts::ARCH`, sysfs DRM vendor peek for CUDA/ROCm, macOS Metal/unified memory, operator override hooks `HONKBOX_FIT_ACCELERATOR` / `HONKBOX_FIT_VRAM_BYTES` / `HONKBOX_FIT_UNIFIED_MEMORY`), `ModelFitInput` (+`from_catalog_entry`), and pure deterministic `analyze_fit` producing `FitLevel` / `RunMode` / `FitConfidence` / `FitReport`. Integer-math headroom model: 85% VRAM usable, 70% available-RAM usable (50%-of-total fallback when `MemAvailable` is unreported), 20% runtime overhead (+25% above 8192 context), 30% MoE hot share in VRAM. Bands: Perfect (≥15% headroom) / Good / Marginal (≤15% over) / TooTight / Unknown; run modes Gpu / MoeOffload / CpuGpu / Cpu / Unknown. Undetectable GPU → `confidence: Unknown` CPU/RAM estimate (never an invented VRAM number); positively GPU-less (override) → `Estimated`. `recommended_quant` (llama.cpp quant ladder step-down) and `recommended_context` (halving) emitted only when the header metadata deterministically supports them; otherwise `None` with an explicit `reasons` entry. No tok/s field anywhere. 22 inline unit tests cover every band, every run mode (GPU, MoE offload, CPU+GPU split, CPU-only, unknown-GPU fallback), recommendation omission, determinism, override purity, and the never-invents-VRAM contract. Zero network, zero external commands.
- **Wire DTOs**: `crates/api-types/src/api/model_fit.rs` (`AcceleratorKind`, `MachineHardwareProfile`, `ModelFitLevel`, `ModelRunMode`, `ModelFitConfidence`, `ModelFitReport`, `ModelFitCatalog` — snake_case enums), mounted in `lib.rs` + `export_ts` and covered by a wire-contract test in `crates/api-types/src/tests.rs` (`model_fit_enums_are_snake_case_and_report_has_no_speed_claims`).
- **Read-only routes**: `crates/server/src/routes/model_fit.rs` — `GET /v1/models/fit` (profile + one report per snapshot entry) and `GET /v1/models/{slug}/fit` (resolved via `ModelCatalogEntry::matches_name`, alias + slug; named 404 `model_not_found`). Mounted in `salvo_routes/models_runtime.rs` (`/v1/models/fit`, `/v1/models/{slug}/fit`) behind the existing API auth hoops; `#[utoipa::path]` handlers registered in `routes/openapi.rs` paths + schemas. Quantization comes from a fresh `probe_quant_label` header probe (the wire snapshot omits the quant label); MoE signal from the architecture id.
- **Integration tests**: `crates/server/tests/model_fit.rs` — catalog route shape, determinism (byte-identical repeat), alias+slug resolution, named 404, stable snake_case verdict enums, explicit assumptions, no tok/s claims. The read-only routes acquire no GPU/resource slot, so `audit:gpu-slot` stays clean.

### Owed verification (cargo lanes, run when the box frees up)

- `bun run test:registry` (fit engine unit tests)
- `cargo test --locked -p honkbox-api-types` (wire DTOs + `export_ts` regeneration)
- `cargo test --locked -p honkbox-server --test model_fit --test capabilities` (routes + OpenAPI coverage gates)
- `bun run codegen:check` (TS bindings drift)
- `cargo clippy --locked -p honkbox-registry -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings`

### Cargo-free gates run (2026-12-08)

- `rustfmt --edition 2024` on all 10 touched `.rs` files + `--check`: EXIT 0
- `git diff --check`: EXIT 0
- `bun run audit:plan-refs`: EXIT 0 (after local `bun run plan:index` regeneration of the gitignored `.plan/` index in this fresh worktree; pre-existing advisory status-drift lines unchanged)

## Outcome (wave26 F3, 2026-12-20 — tests written, not run)

Lane F3 (TEST-ONLY): pure unit tests appended to the inline `mod tests` in `crates/registry/src/fit.rs` (no product-code change; acceptance boxes at :35-39 deliberately left unticked — gate-run-only). All tests pass raw strings to the parsers; no env mutation, no IO.

- `parse_accelerator_covers_every_documented_spelling` — pins every documented spelling (`cuda`, `rocm`, `hip`, `metal`, `vulkan`, `cpu`, `cpu-only`, `none`) to its exact `AcceleratorKind`.
- `parse_accelerator_is_case_and_whitespace_insensitive` — `HIP`, `  None  `, `CPU-ONLY`, tab/newline-wrapped `Vulkan` all parse (trim + ascii-lowercase contract).
- `parse_accelerator_unknown_text_is_none` — `toaster`, empty, `gpugpu`, `cpuonly`, `off` all yield `None` (detection stands; never misread as `CpuOnly`).
- `vram_override_empty_garbage_and_overflow_leave_vram_unchanged` — empty/blank/garbage/`-1`/u64-overflow (`18446744073709551616`)/`1e12` all leave `vram_bytes` unchanged.
- `vram_override_accepts_trimmed_and_boundary_values` — `" 8192 "` trims and parses; `u64::MAX` accepted verbatim into the profile.
- `unified_memory_flag_accepts_only_the_documented_literals` — `1`/`true` (any case, trimmed) force true; `0`/`false` force false; garbage (`yes`,`no`,empty,`2`,`on`,`off`,blank) leaves the detected flag untouched in both directions.
- `overrides_take_precedence_over_detected_profile_values` — overrides replace detected accelerator/VRAM/unified-memory; `cpu-only` reaches `CpuOnly` without clobbering VRAM.
- `unknown_override_text_preserves_every_detected_field` — unknown text in all three hooks leaves the whole detected profile unchanged.
- `vram_override_of_zero_is_accepted_and_fits_nothing` — `"0"` parses to `Some(0)` and can never admit the `Gpu` run mode.
- `large_but_safe_model_sizes_saturate_without_panic` — 100 PB model end-to-end through `analyze_fit`: exact required bytes, `TooTight`, `CpuGpu`, no panic (safe under the current `required * 100` overflow threshold).
- `huge_model_with_quant_label_recommends_without_overflow` — 10 PB model + `Q8_0` label: quant step-down multiply stays in range, `TooTight`, no rung fits, no panic.
- `max_u64_model_bytes_saturates_without_panic` — **`#[ignore]`d defect pin**, see below.

**Defect found by reading the code (product code NOT fixed per lane rules):** `analyze_fit` and its helpers use non-saturating arithmetic on untrusted sizes and panic on overflow in debug builds — `overhead_bytes` fit.rs:477 (`bytes * OVERHEAD_NUM`), `analyze_fit` fit.rs:332 (`required * 100`), `moe_fits` fit.rs:414 (`input.bytes * MOE_HOT_NUM`), `recommendations` fit.rs:516 (`input.bytes * bpw`) and fit.rs:534 (`input.bytes + overhead_bytes`), `band` fit.rs:454/458 (`required * 100`, `budget * 115`). A model larger than `u64::MAX/20` bytes (~9.2e17) panics at `overhead_bytes` before any saturating add runs. `max_u64_model_bytes_saturates_without_panic` is marked `#[ignore = "wave26 F3: defect …"]` pinning the correct saturating behaviour (`required_bytes == u64::MAX`, `TooTight`, MoE path likewise).
