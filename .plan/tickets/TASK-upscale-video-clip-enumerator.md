<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-clip-enumerator

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Build frames x chunks clip enumerator at route/orchestration layer: split input video into chunk/window-aligned clips, one upscale_video call per clip with per-clip progress plus cancel, then concat. Still-image seed-schedule fan-out does not transfer (validate_batch cap 16 routes/images_inputs.rs:114-137; seed_base.wrapping_add loop routes/images_generate.rs:908-932); video upscale is one FFI call over a frames array (video_upscale.cpp:113-131, header :653-661) with vendor-internal chunking (seedvr2.cpp:74-76, relay_vsr.cpp:146-148). Reuse job-token plus progress machinery. Ground: upscale-video-seam-answers-2026-12-04.md U6, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

**Outcome:** `video_upscale::upscale_video_chain` splits the frame list with
`plan_clips` (`SeedVR2` temporal chunks, tail padded to 1-or-4n+1 and dropped
after; `RelayVSR` windows), runs one `VideoUpscaleBackend::upscale_clip` call
per clip over the entry seam from `TASK-upscale-video-entry`, maps per-clip
progress onto the whole sequence and concatenates in order. A cancel before
or between clips discards the partial result and answers
`VideoError::Cancelled`; a backend that polls per frame can cancel inside a
clip (`StubVideoUpscaler` does), the vendor call cannot. Tests cover
concatenation and padding, cancel between clips, the `RelayVSR` window path
and the clip plan.
