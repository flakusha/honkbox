# TASK: Splat turntable job (vkgs preset ring)

Status: done
**Scope:** 3D/assets external-tool jobs and bundles: render-critique-loop, splat-turntable-job, model-bundle-validation, blender-rigging, polyhaven-cc0-seed-library
Priority: P2
Epic: epic-3d-capture
Owner: unassigned
Acceptance: a `.ply` artifact in → `output_turntable.webp` + frames in the job bundle, same manifest shape as the Blender turntable.
Verification: supervised headless run on a static fixture; `cargo test --locked -p honkbox-server`
Outcome: `crates/external-tools` gained a shared process-group supervisor and `splat_turntable`: closed camera presets, a sequencefile generator, bounded vkgs render and ffmpeg/webp pack, per-frame PNG/dimension/hash checks and a manifest with exact argv, tool/license notes. Fake-binary tests cover the full bundle, absent tools by name, bounds and malformed seeds; the live GPU test is `#[ignore]`. Scoped tests 142 passed/5 ignored, clippy `-D warnings` + fmt clean. Server kind/job route NOT wired or executed. Gap: upstream preset JSON schema and sequencefile terminator remain unverified without a local vkgs binary; the ignored live test is the acceptance gate for that contract.
Links: `.tmp/research/splat-generation-rendering-idol-vkgs-2026-11-20.md` §4B, `TASK-splat-render-vkgs-probe.md`, `FEAT-blender-job-route.md`
Resources: per-job tmp dirs; frames disposed after webp pack unless kept

## Change

- `kind=splat-render` supervised job: inputs from the artifact store by id,
  generated `job.cfg` (load → N `--activateCameraPreset` × `--screenshot`),
  `--headless 1`, progress = frames/total, cancel = kill group + lease release.
- `_camera.json` (IDOL output) seeds preset 0 = the input view; novel-view
  angle packs reuse the same path with fixed azimuths (E4 anchor pattern).
- Artifacts hashed into the manifest; ffmpeg/webp assembly argv recorded.

## Remaining

The server job kind/route is not wired or executed; the tool exists at
`crates/external-tools/src/splat_turntable.rs`.

## Acceptance detail

- Blocked on the vkgs probe passing on this box. Output bundle shape
  mirrors the Blender job (`output_turntable.webp` + `manifest.json`).

## Blocked
> Superseded 2026-12-13: the block below is the dated 2026-12-05 state. The tool landed in `crates/external-tools/src/splat_turntable.rs` (see Outcome above; registry close f61dfb82, 2026-12-06); the server kind/route remains unwired per `## Remaining`. Kept as history.

No code is written (2026-12-05, lane `feat/p3-comfy-media`). The driver's
`job.cfg` and argv cannot be authored from a verified source:

- The vkgs camera-preset file format is unknown. `crates/external-tools`
  records only that presets are loaded with `--loadCameraPresets`; neither
  the repo nor `.tmp/research/splat-generation-rendering-idol-vkgs-2026-11-20.md`
  states the preset JSON schema (position/target/up, or
  azimuth/elevation/distance plus field of view).
- The azimuth knob in `job.cfg` is unknown: whether a turntable angle is a
  preset index alone (`--activateCameraPreset N`) or also a flag inside a
  `SEQUENCE` block.
- There is no binary to probe: `vk_gaussian_splatting` is not staged on this
  box, so `--help` cannot answer either question.

Unblock by staging the binary and reading its `--help` and a sample preset
file, or by citing the upstream source for both. Then: `kind=splat-render`
supervised job, fake-binary tests plus an `#[ignore]` live test.

**Resolved:** 2026-12-06 registry-driven close: git issue 37f6506 (registry tip: f61dfb82 Konstantin Fedotov Close issue)
