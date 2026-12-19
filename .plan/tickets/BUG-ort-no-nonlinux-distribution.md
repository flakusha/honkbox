# BUG: `ort` has no matching ONNX Runtime prebuilt for Windows/macOS — `audio-vad` cannot link off Linux

Status: proposed
Priority: P1
Epic: none
Owner: unassigned
Acceptance: `cargo build --release --locked -p honkbox-server --features audio-vad` links on `x86_64-pc-windows-msvc` and `aarch64-apple-darwin`; or the feature is explicitly enabled per-OS with `capabilities.features.vad` reporting the truth in every shipped artifact (no build that claims VAD without a linked ONNX Runtime, no build that links a runtime it cannot load at runtime).
Verification: on windows-latest and macos-latest runners: `cargo build --release --locked -p honkbox-server --features audio-vad` exits 0; the packaged artifact contains the runtime it needs (`DirectML.dll` for the Windows DirectML build) and `GET /v1/capabilities` reports `features.vad` matching the shipped feature set.
Links: `.tmp/research/ReviewedReleaseBuild.md` §0.2, §2, §5.2; `crates/audio-worker/Cargo.toml:11,18,23`; `crates/server/Cargo.toml:178`; `ort` 2.0.0-rc.15 `Cargo.toml:159-167`; `ort-sys-2.0.0-rc.15/build/download/dist.tsv`; `ort-sys-2.0.0-rc.15/build/download/resolve.rs:51-131`; `ort-sys-2.0.0-rc.15/src/link_error.rs:14-23`; measured dist contents `.tmp/research/scratch/ort-win-probe.txt`, `.tmp/research/scratch/ort-mac-all.txt`
Resources: no GPU; one link-only cargo invocation per OS; the ONNX Runtime dists are ~10-31 MB each

## Symptom

`ort` is pulled into the build by the `audio-vad` feature. Its default features enable
`download-binaries`, so the build script tries to fetch a prebuilt ONNX Runtime that
matches the requested feature set. There is no such prebuilt for Windows or macOS, so
the build fails at link time with:

```
!!! The ort-sys crate did not download prebuilt binaries because there are no builds
available that satisfy the requested feature set '(no features)'.
You can enable the `lax-feature-matching` Cargo feature to have ort pick the best fit …
```

(`ort-sys-2.0.0-rc.15/src/link_error.rs:14-23`.)

## Evidence

- `crates/audio-worker/Cargo.toml:18` — `vad = ["dep:ort"]`; `:23` — `ort = { version =
  "=2.0.0-rc.15", optional = true }` with **default features** (no
  `default-features = false`).
- `crates/server/Cargo.toml:178` — the server `audio-vad` feature forwards to
  `honkbox-audio-worker/vad`; `:189` — the `release` set includes `audio-vad`.
- `ort` 2.0.0-rc.15 `Cargo.toml:159-167` — `default = ["std", "ndarray", "tracing",
  "download-binaries", "tls-native", "copy-dylibs", "api-31"]`; `:169` —
  `download-binaries = ["ort-sys/download-binaries"]`.
- `ort-sys-2.0.0-rc.15/build/download/dist.tsv` — the prebuilt table: a `none`
  (no-features) row exists **only** for `x86_64-unknown-linux-gnu` and
  `aarch64-unknown-linux-gnu`. `aarch64-apple-darwin` has `coreml` and
  `coreml,webgpu`; `x86_64-pc-windows-msvc` has `directml`, `webgpu`, `openvino`,
  `nvrtx,directml`, `cuda13,tensorrt,nvrtx,directml`; **`x86_64-apple-darwin` has no
  row at all**.
- `ort-sys-2.0.0-rc.15/build/download/resolve.rs:54-60` — the requested feature set is
  built from the crate's own cuda/tensorrt/directml/… features; with default features
  it is **empty**; `:100-113` — no candidate row for the target means
  "no prebuilt binaries available for target"; `:117-131` — no exact feature-set match
  returns `Err`, which `build/main.rs:100-111` turns into `link_error_bad_dist_features`.
- Measured dist contents: the Linux `none` dist is 10,744,417 B (`curl -sSIL` on the
  `dist.tsv` URL); the macOS arm64 `coreml` dist contains `libonnxruntime.a` =
  83,546,072 B (`.tmp/research/scratch/ort-mac-all.txt`); the Windows `directml` dist
  contains `onnxruntime.lib` = 359,948,106 B plus `DirectML.dll` = 18,527,776 B, and
  the archive references `DML*` symbols (`.tmp/research/scratch/ort-win-probe.txt`).

## Impact

- The `release` feature set cannot link on windows-latest or macos-latest → the v1
  matrix in `.plan/tickets/FEAT-release-builds.md` ships without the Silero VAD
  capability there (`capabilities.features.vad` false — honest, but the capability is
  missing).
- Even after the audio.cpp blocker is fixed (`BUG-audiocpp-vendor-prune-cmake-configure`),
  `release` still cannot link off Linux because of this defect.
- The Windows path additionally carries a runtime dependency: the only usable prebuilt
  is the DirectML build, so `DirectML.dll` (18.5 MB) must ship next to the binary and
  the ONNX Runtime session then runs on the DirectML/CPU EPs of that build.

## Proposed direction

Three options, in the order I would try them:

1. **Enable `ort/lax-feature-matching` and ship the runtime next to the binary.**
   Add `features = ["lax-feature-matching"]` to the `ort` dependency at
   `crates/audio-worker/Cargo.toml:23`. ort then picks the best available dist:
   `directml` on Windows (requires shipping `DirectML.dll`, 18.5 MB, next to the
   executable) and `coreml` on macOS arm64 (no extra file; CoreML is in the OS).
   Cheapest fix, but it changes what the artifact must contain and it needs a
   packaging change for Windows.
2. **Drop the feature on the platforms that cannot link it** — keep `audio-vad` in the
   Linux feature set only and make the Windows/macOS sets explicit (as v1 already
   does). Zero new runtime dependencies; the capability is simply absent on those
   platforms and reported as false.
3. **Compile ONNX Runtime from source for the missing targets** — the upstream escape
   hatch (`ort.pyke.io/setup/linking`, `ORT_LIB_PATH`). Most faithful, heaviest: it
   adds a full ONNX Runtime C++ build to the Windows and macOS CI lanes, which are
   already the slowest legs.

Pinning a different `ort` version only helps if that version publishes the missing
rows; at the pinned 1.31.0 runtime there is no `x86_64-apple-darwin` row, so an
Intel-macOS build cannot be rescued by a version bump alone.

## Acceptance detail

- `audio-vad` either links on all three shipped targets, or is not part of a shipped
  feature set — and `capabilities.features.vad` matches that fact in every artifact.
- If option 1 is taken: the Windows artifact ships `DirectML.dll` and the release
  workflow packages it; the packaged file list is asserted by a test or a checksum
  manifest entry.
- The build-time network fetch of the ONNX Runtime dist is either cached in CI or
  replaced by a vendored runtime, so a CDN outage cannot redden the release build.
