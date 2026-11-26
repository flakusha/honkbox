# FEAT: TRELLIS.2 image/text-to-mesh spike

Status: proposed
Priority: P2
Epic: epic-3d-capture
Owner: unassigned
Acceptance: a prepared image/text prompt produces a structured-latent mesh + PBR bundle through a supervised job; license recorded.
Verification: fixture run on CPU-eager; `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md`, `.tmp/research/gen-flows-props-characters-locations-2026-11-20.md` §4, `FEAT-image-to-3d-idol-spike.md`
Resources: per-test tmp dirs; gated encoders absent → named error, never stub

## Change

- Per-job `supervisor::run` + `residency` GPU-lease lane (`kind=3d-object`):
  uv-managed TRELLIS.2 env (pinned rev, `uv sync --frozen`), structured-latent
  generation, mesh export + PBR bake via existing Blender/OIIO stages.
- Bundle: `.glb` + PBR maps + `output_turntable.webp` (vkgs preset ring) +
  manifest (model rev, seed, mode, gaussian/mesh counts, sha chain).
- VRAM estimate recorded; missing gated encoders / territory restrictions =
  named refusal, never stub.
- License decision on Microsoft weights lands BEFORE the run; recorded as
  primary spike output.
## Notes

- honkbox is an inference provider; model licensing is operator/company
  responsibility, not the app's. Lyra (Nvidia) inference is a separate
  vendor stack and is NOT bundled here.
