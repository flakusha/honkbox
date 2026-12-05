<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-z-image-turbo-admission-delegate

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Admit Z-Image-Turbo by delegating to vendored sd.cpp SdCppPipeline — not native Ash, not reject. Research: `.tmp/research/z-image-turbo-admission-2026-12-04.md`.

Grounded findings: engine in-tree — `README.md:31` (2025/12/01 Z-Image support), MIT (`LICENSE:1-21`), version detection (`model.h:213-220`), blocks+runner (`z_image.hpp:26-564`, `z_image.cpp:6-39`, conditioner `conditioner.hpp:2030,3227-3235` incl. reference-image refusal); sibling DiTs reuse ZImage blocks (`fibo2.hpp:5,148-162`, `llada_image.hpp:13-19`, `ming_image.hpp:5-40`). Preset pins recipe: `preset_builder.rs:596-614` z_image_turbo = 9 steps, CFG 1.0, 1024x512, flash-attn, VAE tiling, schnell VAE; weights leejet GGUF Q4_0/Q5_0/Q8_0/Q2_K + unsloth Qwen3-4B LLM (`:616-644`); quant menu `preset.rs:34-47,71-136` (default Q4_0 `:168`). Plain turbo sets no scheduler — falls to vendor default (`api.rs:1638-1639`); TwinFlow variant uses explicit SMOOTHSTEP (`:863-889`). Native Ash is SD1.5-only (`checkpoint_family.rs:1-20`, `sd.rs:316-325` gate); native Z-Image would be MOSS/Krea2-scale work, disproportionate.

Work: (1) catalog rows x3 (DiT GGUF, Qwen3-4B LLM, schnell VAE) with license evidence, fail-closed; (2) family admission seam enforce=true with named 412s (krea2/admission.rs:55-79 precedent); (3) registry: probe_quant_label reuse + decide diffusion-GGUF slug root (RootKind has no diffusion kind); (4) server wiring: resolve 3 slugs into req.clip->model.llm + req.vae (backends.rs:185-192 resolves one today; wire_model lib.rs:845-855 already takes them); (5) recipe: verify discrete-default vs smoothstep at 9 steps/CFG 1.0, record winner as Recipe constant next to SD15_RECIPE (lib.rs:60-65); extend readiness-marker vocabulary, never whole-family ready=true. Scheduler fit: sd-core has no z-image entry (lib.rs:206-266); fit against TwinFlow smoothstep first. Open: GGUF repo license terms, vendor default scheduler, GGUF-only vs safetensors, operator-path injection (no downloads).

Priority: P1
Effort: Medium
Caveats: TOCTOU: weight files operator-supplied, verify at admission; security: license evidence required per row, fail-closed; authorization: admission seam before device work; parallelism: 3-slot resolution must be atomic per request; lock/unlock lifecycle: device residency follows existing sd-core path; partial failure: named 412s, no half-wired pipeline; rollback: catalog rows removable without code change; stale state: readiness markers per checkpoint, never cached family-wide; data races: none new; idempotency: recipe constant is pure config; observability: log scheduler/sampler winner + quant label per run.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
