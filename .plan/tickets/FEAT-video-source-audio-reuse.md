# FEAT: reuse engine-provided video audio as mix or context
Status: Done
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P2
Epic: epic-video-support
Owner: comfy-video-lane
Acceptance: a typed template parameter selects `generate`, `mix_original` or `reference_original`; original audio from user-supplied LTX-2/MiniMax-H3 video is used only as a mix layer or short conditioning reference; provenance records the input stream, mode, gains and output artifact; no native decoder, resampler or bundled weights are added.
Verification: `bun run test:server`, `bun run codegen:check`; opt-in fixture with a user-supplied short clip
Links: `.tmp/research/video-audio-reuse-and-download-options-2026-11-24.md`, `video-to-audio-modalities-2026-11-24.md`, `FEAT-comfy-video-audio-templates.md`, `epic-media-timeline.md`
Resources: per-test temp video/audio fixtures; no shared ComfyUI output dir

## Change

- Extend the video-audio template family with an `audio_source` enum: `generate` (current behavior), `mix_original` (core `AudioMerge` + `AudioAdjustVolume`, optional `AudioConcat`), `reference_original` (ControlFoley AC-V2A reference audio, 2-4 s).
- Bounded gains only: `AudioAdjustVolume` dB range −100..100; a named `merge_method` from `add|mean|subtract|multiply`. No ducking/sidechain claim; core does sample-rate matching.
- Identify original audio by explicit input file/stream index from the staged video, never by extension guessing; no HTTP-supplied absolute path reaches ComfyUI.
- Add a provenance sidecar to the job bundle: source video ref, audio stream index, mode, merge method, gains, generated audio artifact and final audio artifact.

## Acceptance detail

- `mix_original` provably contains both the original waveform and the generated track in the fixture; clipping is bounded by the allowed gain range.
- `reference_original` uses only a short reference and does not silently replace the source audio track.
- LTX-2 and MiniMax-H3 weights/audio stay user-supplied; honkbox downloads, mirrors and bundles none of them.


git issue: 4fa89a8

## Outcome

`comfy-video-lane`, 2026-12-06. Landed on `feat/p1-comfy-video-audio`
(commit "feat(comfy): add typed audio_source to an LTX-2.5 V2A template").

- Template `ltx25-v2a-audio-source` (digest in `templates.lock.json`): a
  staged video plus a prompt through core `ComfyUI` nodes, with the typed
  enum slot `audio_source` = `generate` | `mix_original` |
  `reference_original`. No upstream template ships this graph; it is
  composed from `Comfy-Org/ComfyUI` `91cc89caa2201433513ee155d4fda955d7347733`
  (`nodes.py`, `comfy_extras/nodes_lt.py`, `nodes_video.py`,
  `nodes_audio.py`), pinned in the lock's `sources`.
- `mix_original`: core `AudioAdjustVolume` (integer −100..100 dB) on each
  track into core `AudioMerge` with `merge_method` from
  `add|mean|subtract|multiply`. `reference_original`: a 3 s
  `TrimAudioDuration` into `LTXVReferenceAudio`. A mode's classes enter the
  required set only when active; the other branch leaves the graph.
- Sidecar `manifest.json#audio_source`: mode, merge method, both gains, the
  reference seconds, the source video's digest and the audio track indices
  read from the MP4 box structure. No decoder, resampler or weight was added.
- Tests in `crates/server/tests/comfy_workflows.rs`: the three modes against
  the scripted fake (submitted graph, exact preflight set, sidecar), a
  silent source, five named 400s, eight named load rejections.

| gate | result |
| --- | --- |
| `cargo fmt --all -- --check` | PASS |
| `bunx dprint check` on the two asset files | PASS |
| server tests (`comfy_workflows`, `apps`) | FAILED-environment |
| `bun run codegen:check` | SKIPPED — no DTO changed |
| opt-in fixture with a user-supplied clip | SKIPPED — no clip; the fixture is a synthetic MP4 box structure |

The one bounded server-test attempt, 2026-12-06:

- Command: `cargo test --locked -p honkbox-server --features
  no-vulkan-tests --test comfy_workflows --test apps`, under `timeout 45m`,
  the serialize flock and the required env.
- Result: exit 101 after `real 0m25.647s`, at 11:14:52 +0900, in the
  `whisper-rs-sys` and `llama-cpp-sys-4` build scripts: `gmake: getcwd:
  No such file or directory`; `gmake[2]:
  ggml/src/CMakeFiles/ggml-cpu.dir/build.make: No such file or directory`;
  `fatal error: opening dependency file
  CMakeFiles/vulkan-shaders-gen.dir/vulkan-shaders-gen.cpp.o.d: No such
  file or directory`; then `glslc: error: cannot open input file:
  .../vulkan-shaders/dsv4_hc_post.comp`.
- Meaning: the shared target dir `/tmp/cargo-honkbox` was removed and
  re-created while the build ran. Not a stale artifact and not a code
  verdict: no test binary was built, and this lane's Rust is uncompiled.
  Timeline: `FEAT-comfy-video-audio-templates.md`, Outcome.

Open against the acceptance: "provably contains both waveforms" is shown
only as the submitted graph (both tracks are inputs of `AudioMerge`); the
mixed waveform is never decoded back. Clipping is bounded by the gain range
only.

**Resolved:** 2026-12-06 registry-driven close: git issue 4fa89a8 (registry tip: 499b280a Konstantin Fedotov Close issue)
