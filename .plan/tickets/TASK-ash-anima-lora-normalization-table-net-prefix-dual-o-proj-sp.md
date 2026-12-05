<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Ash Anima LoRA normalization table (net. prefix, o_proj)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Encode the derived normalization table in ash-anima-lora-header-2026-12-04.md §4 as the ash key-mapper spec: prefix-only net. ensure per vendor/diffusion-rs/sys/stable-diffusion.cpp src/name_conversion.cpp:913-919 (dispatched :1145-1146); leaf inventory per src/model/diffusion/anima.hpp:390-404 with attention leaves q/k/v_proj, q/k_norm, mlp layer1/layer2 (:192-197); accept BOTH o_proj (LLMAdapterBlock :306-308) and output_proj (main blocks :399-401) spellings; adapter rows per :341-361 incl biased AdapterMLP leaves 0/2 (:284-289); generic suffix fold (.lora_A/B, .alpha, .scale, .diff per lora.hpp:1676-1709) with transformer. prefix only for transformer_blocks*/single_*/token_refiner (:1723-1733). Kohya blocks_N_ / Diffusers transformer_blocks.N rows stay PROVISIONAL (attn infix vs self_attn undecided) until the real header lands. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
