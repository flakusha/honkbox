<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-vram

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add video-upscale VRAM estimator branch: est = (diffusion_bytes + vae_bytes) + k * chunk_frames * (out_w/16) * (out_h/16) * C_latent * 4B, RelayVSR pair uses (wan_bytes + flash_bytes) weight term with window_size in place of chunk (stable-diffusion.h:639-661; init defaults video_upscale.cpp:162-170). Nominal: 3B bf16 ~6GiB, 7B ~14GiB before VAE+activations. Current code is 1:1 for Upscaler (server/src/catalog.rs:107-132, :118-130; only Sd has overhead :112 +2.5GiB). Calibrate k from one real run. Ground: upscale-video-seam-answers-2026-12-04.md U3-video, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
