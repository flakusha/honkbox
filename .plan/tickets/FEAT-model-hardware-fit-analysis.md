# FEAT: local hardware-fit analysis for model catalog entries

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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
