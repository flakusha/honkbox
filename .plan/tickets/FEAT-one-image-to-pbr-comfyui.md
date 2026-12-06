# FEAT: one-image-to-PBR (CHORD/Marigold via ComfyUI)

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P3
Epic: epic-vector-materials
Owner: comfy-video-lane
Acceptance: a single image yields normal/roughness/metal/AO maps through ComfyUI nodes; maps packaged via OIIO.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md` §3/§4
Resources: per-test tmp dirs

## Change

- Wire CHORD/Marigold ComfyUI nodes for map derivation from one image.
- Feed results into existing OIIO postprocess + bake-manifest.
- No license-gating in app scope; operator/company responsibility.

## Outcome

Already on master and shipped in the curated manifest:
`texture-image-to-pbr` takes one image artifact (slot `image`) and derives
baseColor, normal, roughness, metalness and height maps with the Ubisoft La
Forge CHORD nodes (`ubisoft/ComfyUI-Chord` `53296391fe2cf7f3f370a5c6536dcb2177221257`).
The server holds the produced maps to the landed PBR map-set rules before
the bundle manifest is written (`routes/apps/workflow_map_set.rs`), and the
manifest records each map's `role`, `colorspace`, `width`, `height` and
`sha256` with its `artifact_id`.

- The maps are packaged through the existing OIIO post-process
  (`POST /v1/texture-postprocess`, `routes/texture_postprocess.rs`): it
  takes the artifacts the bundle registered, so the chain is one image →
  map set → artifact ids → OIIO. Nothing new was needed to feed it.
- `ao` is not derived: neither CHORD nor the Marigold template estimates
  ambient occlusion, and the manifest says so
  (`pbr_map_set.missing_required_maps: ["ao"]`). No AO node is authored
  here.

Acceptance is therefore met for normal, roughness and metal maps and for
the OIIO packaging, and not for an AO map. The ticket stays `in-progress`
on that map. Evidence tests already on master:
`map_set_outputs_pass_pbr_validation_into_the_bundle` in
`crates/server/tests/comfy_workflows.rs` (not re-run in this lane).
