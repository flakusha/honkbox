<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-cancel

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Define video upscale cancel semantics: VideoUpscaler::upscale (vendor/.../src/pipeline/video_upscale.cpp:113-146) makes one blocking model_->upscale call (:142) with no cancel check; chunk loops emit progress only (seedvr2.cpp:140-141, relay_vsr.cpp:177-178), no get_cancel_flag anywhere on the path, unlike still/video gen (diffusion_engine.cpp:284-294). A cancel lands before the FFI call or after it returns (jobs.rs:44-54 pattern). Ticket: vendor-or-wrapper cancel seam (poll token between chunks in a honkbox-side chunk driver) or accept run-to-completion and mark interruptible:false. Ground: upscale-video-seam-answers-2026-12-04.md U5, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

**Outcome:** Cancel semantics are explicit. `UpscaleCancelSemantics`
(`granularity` + `interruptible`) is exposed on `SdPipeline`; the default and
the vendored `VideoUpscalePipeline` report `VENDOR` (`BetweenClips`,
`interruptible: false`) because `upscale_video` is one blocking FFI call with
no `get_cancel_flag` on the path, while `StubPipeline` reports `PER_FRAME`
because it polls the flag before each frame. `upscale_video_chain` checks the
flag before every clip and discards partial output on cancel, so a cancel
lands before a call or between clips even for the vendor. A unit test pins
both semantics and the chain tests pin the discard behavior.
