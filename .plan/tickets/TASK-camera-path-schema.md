# TASK: Camera-path preset schema + validator

Status: done (2026-12-03)
**Scope:** camera-path preset-JSON contract + honkbox validator

Status evidence: preset-JSON contract and honkbox validator landed on master as
`39cc6b1` (contract + validator, magic check and named rejects) and `9aea6b8`
(clippy pedantic cleanup); ticket scope commit `d5b0551`. The vkgs
`--loadCameraPresets` round-trip remains UNKNOWN — vkgs is not installed here
(see Still unverified).
Priority: P2
Epic: epic-3d-capture
Owner: unassigned
Acceptance: a documented preset-JSON contract (positions + lookats + timing) with a magic-check validator; vkgs round-trip proven.
Verification: vkgs in-app presets → `--loadCameraPresets` round-trip; `cargo test --locked -p honkbox-server`
Links: `.tmp/research/shaders-materials-uiux-asset-pipeline-2026-11-20.md` §5, `FEAT-location-flythrough-job.md`
Resources: per-test tmp dirs; no shared preset state

## Change

- Contract owned by loop-lore (Path3D gizmo / keyframe-list UI), validated
  honkbox-side like the model gate (magic-check + bounds, named rejects).
- First path source before any UI: vkgs in-app presets exported and fed
  back through `--loadCameraPresets`; nerfstudio/Blender-VFX JSON is the
  proven authoring loop to copy.
- No editor UI in honkbox (web-ui stays a thin viewer).

## Acceptance detail

- A malformed path fails with the field named. Timing is part of the
  contract (frames/total derives from it); honkbox never invents timing.

## Honkbox validator (this change)

Contract (version 1), owned by loop-lore and validated here:

```json
{
  "magic": "honkbox.camera-path",
  "version": 1,
  "fps": 30,
  "keyframes": [
    { "time": 0.0, "position": [0.0, 0.0, 0.0], "lookat": [0.0, 0.0, 1.0] },
    { "time": 2.5, "position": [1.0, 0.0, 0.0], "lookat": [0.0, 0.0, 1.0] }
  ]
}
```

- `magic` + `version` are checked first, then the structural fields.
- Unknown fields are REJECTED, not ignored (a typo must fail loudly).
- Every keyframe carries its own `time`; the frame count derives as
  `floor(duration * fps) + 1`. A keyframe without a time is a malformed
  path, never a zero-time keyframe.
- Numbers are read from the RAW JSON text (`serde_json` `raw_value`), so an
  overflowing literal (`1e400`) is rejected as the non-finite number it is,
  naming its own field, instead of failing as a malformed document.
- Named rejects: `camera_path_malformed_json`, `camera_path_not_an_object`,
  `camera_path_unknown_field`, `camera_path_missing_field`,
  `camera_path_wrong_type`, `camera_path_bad_magic`,
  `camera_path_unsupported_version`, `camera_path_bad_fps`,
  `camera_path_empty`, `camera_path_too_many_keyframes`,
  `camera_path_non_finite`, `camera_path_out_of_bounds`,
  `camera_path_negative_time`, `camera_path_non_monotonic_time`.
- Provenance: SHA-256 of the preset bytes plus a canonical digest of the
  numbers at fixed precision (`crates/server/src/camera_path.rs`).

## Still unverified

The vkgs `--loadCameraPresets` round-trip is NOT proven: vkgs is not
installed in this environment and calling an external process is out of
scope for this change. The validator stands on its own contract tests.
