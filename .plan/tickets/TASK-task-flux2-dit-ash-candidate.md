<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-flux2-dit-ash-candidate

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Research candidate for FLUX.2-dev T2I DiT on the landed dit/ + Krea2 substrate. Research: `.tmp/research/flux2-dit-ash-2026-12-04.md`. Verdict: real candidate, NC-gated, one honest path — FLUX.2-dev is Non-Commercial v2.1 (catalog gated:true), schnell stays the only commercial proof target.

Grounded deltas vs FLUX.1 (base `flux.hpp:38-60`, flux2 branch `flux.hpp:90-102`, detection `flux.hpp:123-181`): hidden 3072/24 heads same; depths weight-detected (double_blocks/single_blocks); in/out 64->128 packed VAE latents; patch 2->1; MLP 4.0/GELU -> 3.0/SiLU; RoPE axial {16,56,56} theta 10000 -> 4-axis {32,32,32,32} theta 2000; qkv bias on->off; modulation per-block -> shared.

Four DiT gaps vs landed patterns: (1) RoPE 4-axis layout + packed text/image id builder — extend `dit/positions.rs:14-37`, upstream `rope.hpp:463-507`; landed `dit/block.rs:182-236` rope_axes, `decoder_ops.rs:118-138`. (2) AdaLN shared-modulation + double/single-stream columns — small, Krea2 7-col precedent (`krea2/block.rs:36`). (3) Packed joint attention over existing mask builder (`qwen_image21.rs:13-45` SegmentKind precedent, `krea2/block.rs:28-37` GQA); text segment visibility open. (4) Guidance distillation: probe `guidance_in.in_layer.weight` (`flux.hpp:66-71`); dev keeps guidance path, klein drops it; `conditioning.rs:77-83` Cfg takes caller embeddings either way — record per-checkpoint guidance-tensor presence, refuse cleanly without it. Needs: flux2 key map + geometry (checkpoint_family.rs:11-20 has no DiT family), shared T5 tower (tokenizer.rs CLIP-BPE-only), VAE done (`vae_family.rs:216-245` FLUX2_SMALL), Euler done (`dit/flow.rs:68-105`). BFL reference code license UNKNOWN — do not derive.

Priority: P2
Effort: Medium
Caveats: TOCTOU n/a; security: NC v2.1 weights user-supplied only, current gate refuses, never bundle; authorization: admission gate before device/checkpoint work; parallelism: concat/tower-split wiring must preserve segment order; lock/unlock lifecycle: n/a; partial failure: refuse cleanly on missing guidance tensor; rollback: family stays Unknown until spec lands; stale state: weight-detected depths re-read per checkpoint; data races: none; idempotency: n/a; observability: record guidance-tensor presence + shift per run.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
