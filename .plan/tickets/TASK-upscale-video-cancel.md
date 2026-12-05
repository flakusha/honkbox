<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-cancel

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Define video upscale cancel semantics: VideoUpscaler::upscale (vendor/.../src/pipeline/video_upscale.cpp:113-146) makes one blocking model_->upscale call (:142) with no cancel check; chunk loops emit progress only (seedvr2.cpp:140-141, relay_vsr.cpp:177-178), no get_cancel_flag anywhere on the path, unlike still/video gen (diffusion_engine.cpp:284-294). A cancel lands before the FFI call or after it returns (jobs.rs:44-54 pattern). Ticket: vendor-or-wrapper cancel seam (poll token between chunks in a honkbox-side chunk driver) or accept run-to-completion and mark interruptible:false. Ground: upscale-video-seam-answers-2026-12-04.md U5, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
