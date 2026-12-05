<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Ash Anima DiT forward slice (new anima module + cross-attn path)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

New ash-backend/src/anima* module reusing dit/ (FlowDitSpec is family-agnostic per dit/spec.rs:54-69) plus a NEW cross-attn path: dit/block.rs DitBlockWeights is single-stream self-attn only and cannot carry Anima cross_attn (AnimaAttention(hidden,1024) per anima.hpp:390-404) or the adaln_modulation self/cross/mlp triple. Loader/key-mapper/apply live in the new lora* module (none exists today); relax the AshSdPipeline loras rejection (sd.rs:212-233) per-family as G1/G2 land; VAE side reuses the QwenImage21 bind (vae_family.rs:21-28, pinned to wan_vae.hpp) wired to the new pipeline, no new VAE (per ash-anima-lora-header-2026-12-04.md §6). Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
