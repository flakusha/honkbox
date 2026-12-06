# FEAT: Video generation spike (ComfyUI + ffmpeg)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P3
Epic: epic-video-support
Owner: comfy-video-lane
Acceptance: a short clip renders through ComfyUI video nodes + ffmpeg packaging; manifest records model rev/seed/frames.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md`, `FEAT-comfy-video-audio-templates.md`
Resources: per-test tmp dirs

## Change

- Wire ComfyUI video nodes (frame gen + encode) as a supervised job.
- Package via ffmpeg into mp4/webm; manifest with sha chain.
- No license-gating in app scope; operator/company responsibility.
- Deferred: world/scene generators (Lyra) until named consumer + licence review.

## Outcome

Already satisfied on `feat/p1-comfy-video-audio` by the landed templates
(`ltx25-t2v`, `ltx25-i2v`, `h3-t2v`, `wan21-t2v-1_3b`):

- A short clip renders through the `ComfyUI` video nodes as a typed job
  (`CreateVideo` → `SaveVideo`), and `SaveVideo` packages it with the core's
  own encoder: MP4, or WebM when the declared output extension is `webm`.
- `manifest.json` records the model revisions as pinned weight digests
  (`weights[]`), the graph digest, and a `video` sidecar with `seed`,
  `frames`, `fps`, `width`, `height` and `steps`; each output row carries
  its own `sha256` and `artifact_id`, so the chain request → graph →
  weights → outputs is complete.
- Offline tests for those runs are in `crates/server/tests/comfy_workflows.rs`
  (added in this lane; never compiled, see the gate table).

Not done: honkbox does not invoke `ffmpeg`. `FEAT-comfy-video-audio-templates`
lists FFmpeg integration as a non-goal and `TASK-video-mux` owns the mux
seam, so this spike stays `in-progress` on that point. The frame-sequence
bundle seam of the unmerged `feat/p3-video-jobs` would replace
the `SaveImage` frame output and the per-template sidecar used here.

| gate | result |
| --- | --- |
| `cargo fmt --all -- --check` | PASS |
| server tests (`comfy_workflows`, `apps`) | FAILED-environment |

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
