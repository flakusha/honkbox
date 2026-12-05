<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-wan2x-native-ash-slice

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Research slice for a native Ash Wan 2.x video-DiT path. Research: `.tmp/research/wan2x-native-ash-2026-12-04.md`. Verdict is deferral-confirmed: the pin already runs Wan end to end and Ash has no video path at all.

Grounded findings: DiT T2V default dim 2048/16 heads/32 layers/ffn 8192/text 512x4096 (`wan.hpp:23-50`); scale ladder 1.3B=1536-wide/12 layers, 14B=5120/40, 5B=3074/24 (`wan.hpp:48`); 3D patch (1,2,2), axial RoPE {44,42,42} theta 10000 (`wan.hpp:25,47-50`); QK-norm + adain attn_norm (`wan.hpp:42-44`); flow matching FLOW_PRED shift 5.0 Euler+discrete (`wan.cpp:65-67`); 3D causal VAE WAN kind video_tae (`wan.cpp:61-64`, `wan_vae.hpp:1496-1506`); T5(+CLIP) embedder, I2V CLIP-vision, S2V wav2vec2 (`wan.cpp:12-17,30-49`). Ash reuse: `dit/spec.rs:9-28` PositionAxes::Video, `dit/flow.rs:40-105`, `dit/predict.rs`, `patchify3d_rope_stub.rs:27-46`, `vae_family.rs:247-267`.

Build order: FFI spike first (TASK-video-ffi-spike pattern, zero Ash work, stays delegated to sd-core), then shared T5 tower (biggest gap; tokenizer.rs is CLIP-BPE-only), then 3D VAE decode over (f-1)/4+1 latents, then single Wan 1.3B T2V block + one Euler step over synthetic shapes reusing dit/ + krea2/block.rs GQA+AdaLN precedent. Stays delegated permanently: muxing/FFmpeg, ComfyUI workflows, weight hosting, license acceptance. Weights Apache-2.0 reported, user-supplied only, no local Wan weights. Open: default step counts, 2.2 TI2V/S2V license text, UMT5-vs-T5 tower.

Priority: P2
Effort: Medium
Caveats: TOCTOU n/a (no shared mutable state in research slice); security: user-supplied weights only, never bundled; authorization: operator supplies checkpoint; parallelism: temporal tiling must not race frame writes; lock/unlock lifecycle: VAE tiled decode must release device memory per tile; partial failure: synthetic-shape tests until real checkpoint; rollback: slice lands behind family gate, Unknown by default; stale state: frame lattice (f-1)/4+1 must be recomputed per request; data races: none (CPU synthetic); idempotency: n/a; observability: record shift/steps/scheduler per run.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
