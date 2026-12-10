<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-sidecar

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Extend sidecar and artifact layout for video upscale, no new route: HiresRecord{upscaler,target,scale,denoising_strength} (server/src/jobs.rs:258-268) is latent-only single-image geometry today; add video fields (model, frames/fps/chunk) plus multi-frame artifact layout. Reuse mode-agnostic bundle machinery: write_generation_bundle (routes/images_generate.rs:252-264), batch variant (:315-330), records/artifacts (:1090-1179, :1183-1203), BundleInputs (jobs.rs:172-235), write_bundle (jobs.rs:282-288). Ground: upscale-video-seam-answers-2026-12-04.md U10-shape, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

**Outcome:** `HiresRecord` gains an optional `video: VideoUpscaleRecord`
(family, model, scale, frames, fps, chunk, window, seed, source geometry),
serialized only when present so existing sidecars and their `inputs_sha256`
are unchanged. `jobs::write_video_upscale_bundle` writes the multi-frame
layout (`frame_{nnnn}.png` per output frame) plus a `timeline.json` sidecar
with the same byte cap and atomic-write discipline as the single-image
bundle, sidecar last. No new route or response DTO. The jobs unit test
writes two frames and asserts the timeline record.
