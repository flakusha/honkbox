<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-video-entry

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add sd-core upscale_video entry: SeedVR2 first, RelayVSR window second, over video_upscaler_ctx (stable-diffusion.h:639-671; no SeedVR/RelayVSR/upscaler_ctx in sd-core today, vendor-only). New sd-core API takes frame array (equal-dims validation video_upscale.cpp:113-131), SeedVR2 temporal_chunk_size default 5 / RelayVSR window_size default 16 (video_upscale.cpp:162-170), and accepts the cancel AtomicBool from day one per SdPipeline::generate(req, &AtomicBool) (sd-core/src/lib.rs:485-489; bridge images_generate.rs:533-539). Ground: upscale-video-seam-answers-2026-12-04.md U5/U6, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

Implemented 2026-12-10 (lane `feat/r8-satellites-video-entry-2026-12-10`):
the sd-core entry seam over the vendor video-upscaler C API
(`new_video_upscaler_ctx`/`upscale_video`). SeedVR2 first, RelayVSR
window second — the engine picks by checkpoint; honkbox only names
which vendor knob applies. Alternatives: a route/DTO entry (rejected:
clip enumerator/sidecar/VRAM/cancel tickets own those layers; entry
is the library seam like `video::generate_clip`), calling the sys
crate directly from sd-core (rejected: mirrors `gen_video`, FFI stays
behind the diffusion-rs wrapper captured as vendor patch 0010).
Weights are user-supplied local paths, existence-checked loudly;
nothing is downloaded.

**Outcome:**

- `crates/sd-core/src/video_upscale.rs`: `VideoUpscaleRequest::validate`
  (nonempty frames, equal dimensions, RGBA len check, fps > 0,
  SeedVR2 chunk 1-or-4n+1 default 5, RelayVSR window default 16,
  RelayVSR factor 0/2/4) always compiled; `upscale_video(components,
  request, &AtomicBool)` loads weights only behind the `video`
  feature and answers `VideoError::Cancelled` on a pre-set flag
  without touching weights or engine (vendor has no mid-call cancel
  hook — the cancel ticket owns that seam).
- Vendor patch `0010-video-upscale-api.patch` (+ manifest entry):
  `diffusion_rs::api::upscale_video` wrapper owning ctx/result
  lifetimes; `sync --dry-run` converged including 0010.
- Tests: pure contract 6 passed (`cargo test -p honkbox-sd-core
  video_upscale`), 7 passed with `--features video` (adds
  cancel-before-start); clippy `-D warnings` clean in both modes;
  fmt clean.

**Chain follow-up (2026-12-11):** the clip enumerator, sidecar, VRAM and
cancel tickets landed on top of this seam without changing it
(`upscale_video_chain` + `VideoUpscaleBackend` in the same module,
`HiresRecord.video` + `write_video_upscale_bundle` in the server,
frame-scaled VRAM branch, and `UpscaleCancelSemantics`). The entry
remains Done.

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

**Resolved:** 2026-12-10 registry-driven close: git issue 1495843 (registry tip: 63242ff6 Konstantin Fedotov Close issue)
