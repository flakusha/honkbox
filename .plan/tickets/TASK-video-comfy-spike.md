# TASK: Video ComfyUI spike (Wan 2.1 1.3B T2V)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P2
Epic: epic-video-support
Owner: comfy-video-lane
Acceptance: a short clip renders via ComfyUI Wan 2.1 1.3B T2V template; frames + sidecar land in job bundle; VRAM tier documented.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md` §3/§4, `FEAT-comfy-video-audio-templates.md`
Resources: per-test tmp dirs

## Change

- Reroute TASK-video-ffi-spike question through probed ComfyUI server (Wan 2.1 1.3B T2V, short clip, recorded template hash).
- Zero new Rust deps; reuse lease/cancel/job-bundle machinery.
- Keep native FFI as fallback only if ComfyUI-video fails the spike.
- No license-gating in app scope; operator/company responsibility.

## Outcome

`comfy-video-lane`, 2026-12-06. Landed on `feat/p1-comfy-video-audio`
(commit "feat(comfy): add Wan 2.1 1.3B T2V template with frames bundle").

- Template `wan21-t2v-1_3b` (digest in `templates.lock.json`): the official
  `Comfy-Org/workflow_templates` `templates/text_to_video_wan.json` at
  `be42bbea934d80421cbb5b3c3959850af54f46bd` as an API graph, plus one
  `SaveImage` node so the decoded frames land in the job bundle next to the
  muxed MP4 and `manifest.json` (the sidecar: frames, fps, size, steps,
  seed, and the pinned weights). Class sources pinned in the lock.
- No new Rust code: the template uses the typed seam as landed. Zero new
  dependencies.
- Test in `crates/server/tests/comfy_workflows.rs`: the run through the
  scripted fake asserts the bundle members (MP4, one PNG per frame,
  manifest), the sidecar values, the three pinned weights and the exact
  preflight set.
- VRAM tier: documented as unmeasured in
  `crates/server/assets/comfy_workflows/README.md`.

| gate | result |
| --- | --- |
| `cargo fmt --all -- --check` | PASS |
| `bunx dprint check` on the two asset files | PASS |
| server tests (`comfy_workflows`, `apps`) | FAILED-environment |
| a short clip rendered for real | SKIPPED — no `ComfyUI` instance and no licensed weights; the native FFI fallback question is therefore still open |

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
