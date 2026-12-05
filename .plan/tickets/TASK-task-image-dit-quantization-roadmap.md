<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-image-dit-quantization-roadmap

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Cheapest-first quantization roadmap for MOSS/Krea2/Qwen-DiT/Anima diffusion weights. Research: `.tmp/research/image-dit-quantization-2026-12-04.md`. Verdict: extend the existing wrapper + guard pattern outward; no new framework. Current repo quant is LLM-GGUF-only: zero GPTQ/AWQ/torchao/bitsandbytes hits in crates/; what exists is GGUF header identity (probe_quant_label), KV-cache quant DTO, Ash CPU Q8_0/Q4_K oracle + Vulkan Q8_0 dequant, test-only int8 coopmat.

Grounded findings: TASK-honkbox-quantize-wrapper scope is offline `honkbox quantize` subprocess to llama-quantize + imatrix + requantize guard, no HTTP/bundled corpus (upstream vocab `quantize/README.md:54-67`). sd.cpp side is export-time conversion not QAT/GPTQ/AWQ (`convert.cpp:38-72` TensorTypeRules, `:466-475` BF16/F16/F32 policy; no GPTQ/AWQ/QAT symbols in vendored tree). Shipping form is pre-quantized GGUF (leejet, QuantStack, Bedovyy, realrebelai, unsloth/mradermacher — `preset_builder.rs:616-644,708-723,1192-1271,1754-1799`). Runtime low-precision exists: i8 convrot (`core/cpu/int8.cpp:33-171`), CUDA i8/BF16 (`int8.cu:30-79`, `bf16.cu:26-144`); fp16 safety precedent (`preset.rs:24-26`, `preset_builder.rs:225-230`).

Roadmap: (1) fp16/bf16 everywhere (free, safetensors baseline); (2) Q8_0 near-lossless (dequant already in Ash CPU+Vulkan+sd.cpp); (3) int8 dynamic (sd.cpp runtime paths; Ash coopmat test-only — no productization without parity harness); (4) Q4_K/Q5_K + imatrix (reuse wrapper two-phase flow + KLD-style image honesty gate). GPTQ/AWQ/QAT deferred — revisit only with pinned upstream, never bespoke. Per-family: Z-Image Q4_0 default, Qwen-Image Q2_K default + flow_shift re-check, Krea2-Turbo Q3_K default tightest gate, Anima most headroom, MOSS safetensors-native fp16/bf16 only (no vendor GGUF, failed-closed manifest). New scope: allow-list GGUF-DiT operator quantize, image honesty-gate metric (no ticket yet), catalog sha256 signer for operator-quantized GGUFs.

Priority: P1
Effort: Medium
Caveats: TOCTOU: requantize guard via probe_quant_label before spawn; security: operator-local corpus only, no HTTP/bundled corpus; authorization: allow-list families only, MOSS stays fp16; parallelism: subprocess-delegate, no Rust port; lock/unlock lifecycle: n/a; partial failure: K-quants require image gate pass first; rollback: curated pre-quantized GGUFs remain untouched; stale state: quant label re-probed per file; data races: none; idempotency: requantize guard prevents double-quant; observability: KLD/perplexity scoreboard for LLM side, image hash/perceptual delta for diffusion.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
