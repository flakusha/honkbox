# TASK: Video ComfyUI spike (Wan 2.1 1.3B T2V)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P2
Epic: epic-video-support
Owner: unassigned
Acceptance: a short clip renders via ComfyUI Wan 2.1 1.3B T2V template; frames + sidecar land in job bundle; VRAM tier documented.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md` §3/§4, `FEAT-comfy-video-audio-templates.md`
Resources: per-test tmp dirs

## Change

- Reroute TASK-video-ffi-spike question through probed ComfyUI server (Wan 2.1 1.3B T2V, short clip, recorded template hash).
- Zero new Rust deps; reuse lease/cancel/job-bundle machinery.
- Keep native FFI as fallback only if ComfyUI-video fails the spike.
- No license-gating in app scope; operator/company responsibility.
