<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-entry

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** In Progress
**Scope:** R8 satellites: video upscale entry seam in sd-core
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add sd-core upscale_video entry: SeedVR2 first, RelayVSR window second, over video_upscaler_ctx (stable-diffusion.h:639-671; no SeedVR/RelayVSR/upscaler_ctx in sd-core today, vendor-only). New sd-core API takes frame array (equal-dims validation video_upscale.cpp:113-131), SeedVR2 temporal_chunk_size default 5 / RelayVSR window_size default 16 (video_upscale.cpp:162-170), and accepts the cancel AtomicBool from day one per SdPipeline::generate(req, &AtomicBool) (sd-core/src/lib.rs:485-489; bridge images_generate.rs:533-539). Ground: upscale-video-seam-answers-2026-12-04.md U5/U6, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
