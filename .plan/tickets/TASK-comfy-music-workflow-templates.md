# TASK: ComfyUI music/ambient workflow templates

Status: proposed
Priority: P3
Epic: epic-audio-pipeline
Owner: unassigned
Acceptance: pinned Stable Audio Open / MusicGen templates for ambient loops + SFX; manifest-hash + validation shape; consumption target loop-lore soundscape.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md` §3/§4
Resources: per-test tmp dirs

## Change

- Add ComfyUI music/ambient templates (`ambient-loop`, `sfx-spot`) mirroring texture-template shape.
- Verify weights per-model before pinning.
- No license-gating in app scope; operator/company responsibility.
- Consumption target is loop-lore soundscape, not a route.
