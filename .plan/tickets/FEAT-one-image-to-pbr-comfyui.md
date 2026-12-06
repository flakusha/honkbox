# FEAT: one-image-to-PBR (CHORD/Marigold via ComfyUI)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P3
Epic: epic-vector-materials
Owner: unassigned
Acceptance: a single image yields normal/roughness/metal/AO maps through ComfyUI nodes; maps packaged via OIIO.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md` §3/§4
Resources: per-test tmp dirs

## Change

- Wire CHORD/Marigold ComfyUI nodes for map derivation from one image.
- Feed results into existing OIIO postprocess + bake-manifest.
- No license-gating in app scope; operator/company responsibility.
