<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Qwen DiT block slice on dit/block.rs pattern

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** done
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Build the Qwen-Image 2.1 DiT block (hidden 4096, out 64, img_norm1/2, img_mlp gate_up/proj/gate_layer/out, modulation.1 hidden-to-4x-hidden, norm_out, proj_out hidden-to-64, QwenImageAttention, time_text_embed.timestep_embedder, img_in) on the shared crates/ash-backend/src/dit/block.rs modulation pattern (:125, six-vector projection :312-315) as krea2/block.rs:21 and moss_gpu.rs:15 already do; no third modulation helper. qwen_image21.rs:1-8 is attention/prefix only today. Per ash-qkm-gaps-stage2-2026-12-04.md §1.1. Lands with its own test; invents no weights. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated

Superseded by TASK-ash-qwen-image21-dit-block (duplicate; kept ticket owns the work).
