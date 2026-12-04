# TASK: ComfyUI music/ambient workflow templates

Status: proposed
Priority: P3
Epic: epic-audio-streaming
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


## Note (2026-12-03)

Manifest shard landed (`crates/server/assets/comfy_workflows/templates.json`,
companion README and offline parse test). Weight pinning and live validation
remain unverified; status stays proposed/in_progress. Acceptance is not
claimed.
