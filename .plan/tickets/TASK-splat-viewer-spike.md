# TASK: Gaussian-splat viewer spike

Status: in-progress
Priority: P2
Epic: epic-3d-capture
Owner: unassigned
Acceptance: a pre-trained splat scene loads in the web UI with orbit/zoom from a local static fixture.
Verification: `bun run typecheck`, `bun run check`; browser check against fixture
Links: `.tmp/research/ReviewedFullCycle-3D.md`, `ReviewedFullCycle-Blender-Addons.md` (3DGS bridges)
Resources: static fixture under runner tmp; no GPU training, no shared viewer port

## Change

- Embed a WebGL viewer (e.g. Three.js-based GaussianSplats3D or minimal
  antimatter15/splat) served from job artifacts; record the chosen license
  before bundling.
- Accept PLY/SPZ/`.splat` scene files; do not implement training or NeRF
  rendering in this ticket.
- The viewer is read-only; it must not claim byte-identical output across GPUs.

## Acceptance detail

If the spike is not compelling, close the epic's training follow-up as
postponed — no further 3D buildout by default.

## Verified (2026-12-19)

- Self-contained minimal WebGL point-splat viewer in
  `packages/web-ui/src/splat-viewer.ts`; no new dependency and no vendored
  third-party viewer source. Chosen implementation licence: in-repo
  AGPL-3.0-or-later; no external licence needs recording because no
  third-party viewer code is bundled. This is an ISOTROPIC POINT-SPLAT
  viewer: it ignores the per-splat quaternion/rotation and implements no
  anisotropic covariance, so it is NOT full 3D Gaussian-splat rendering.
- `.splat` (32-byte antimatter15/PlayCanvas record layout) and PLY
  (`ascii` / `binary_little_endian`, Gaussian `f_dc_*`/`opacity`/`scale_*`
  or `red`/`green`/`blue`/`alpha`) parse into a read-only scene.
  SPZ is REFUSED, not accepted: `NGSP` is detected and `parseSplatScene`
  throws an explicit unsupported error; `.spz` artifacts route to the viewer
  only to surface that refusal. The "Accept PLY/SPZ/`.splat`" line is
  therefore PARTIALLY UNMET (PLY and `.splat` accepted; SPZ not).
  `packages/web-ui/src/playground-checks.ts` routes `.splat`/`.ply`/`.spz`
  preview artifacts to the viewer and adds a "Preview local fixture" button
  using the deterministic synthetic 24-point fixture in
  `packages/web-ui/src/splat-viewer-fixture.ts` (programmatic fixture chosen
  over a checked-in binary so no file layout change and byte-identical).
- Orbit (pointer drag) and zoom (wheel) camera math, clamping, target
  centering and framing changes are unit-tested in
  `packages/web-ui/src/splat-viewer.test.ts`. Artifact-panel wiring and the
  honest "WebGL unavailable" fallback are tested with DOM doubles in
  `packages/web-ui/src/playground.test.ts` (not a browser); a dispose test
  asserts the viewer removes its canvas, note and status nodes from the host.
- Read-only + GPU-variance note renders beside the canvas; no editing or
  export controls exist.
- Scoped gates: `bun test --isolate packages/web-ui/src/splat-viewer.test.ts
  packages/web-ui/src/playground.test.ts` 34 pass / 0 fail EXIT 0;
  `bun run typecheck` EXIT 0; `dprint check` EXIT 0; `oxlint
  --max-warnings=0` EXIT 0; `bun run lint:padding` EXIT 0.

## Owed gates (2026-12-19)

- Browser check against the fixture: NOT PERFORMED (no browser in this
  lane). Real WebGL rendering, pointer orbit, wheel zoom and visual
  inspection remain UNVERIFIED. The fixture is a synthetic 24-point scene,
  not a pre-trained scene; no browser/WebGL verification was performed.
- SPZ decode/playback: not implemented; `NGSP` SPZ is recognised and
  refused with an explicit message (the repo records the nianticlabs/spz
  licence as unresolved). A trained `.ply`/`.splat` scene load in a real
  browser is likewise unverified.
- Full ticket verification command `bun run check` NOT run in this lane
  (per lane brief); only the scoped gates above were run.

## Landing gates (2026-12-20)

Committed on `lane/wave15-2026-12-19` as `bb6474e0`, then rebased onto master `c240d29d`.

- `bun test --isolate packages/web-ui/src/splat-viewer.test.ts packages/web-ui/src/playground.test.ts`: EXIT 0, 35 pass / 0 fail.
- `bun run typecheck`: EXIT 0.
- `bunx dprint check` on the six touched TS files: EXIT 0.
- `bunx oxlint --max-warnings=0` on the six touched TS files: EXIT 0.

Still Owed (unchanged): browser/WebGL check against the fixture, SPZ decode, pre-trained scene load, and the ticket's full `bun run check`. Status stays `in-progress`.
