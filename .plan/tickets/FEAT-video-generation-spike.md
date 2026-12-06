# FEAT: Video generation spike (ComfyUI + ffmpeg)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P3
Epic: epic-video-support
Owner: unassigned
Acceptance: a short clip renders through ComfyUI video nodes + ffmpeg packaging; manifest records model rev/seed/frames.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md`, `FEAT-comfy-video-audio-templates.md`
Resources: per-test tmp dirs

## Change

- Wire ComfyUI video nodes (frame gen + encode) as a supervised job.
- Package via ffmpeg into mp4/webm; manifest with sha chain.
- No license-gating in app scope; operator/company responsibility.
- Deferred: world/scene generators (Lyra) until named consumer + licence review.
