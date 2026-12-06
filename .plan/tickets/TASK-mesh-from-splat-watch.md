# TASK: Mesh-from-splat watch (no build)

Status: in-progress
Priority: P3
Epic: epic-3d-capture
Owner: docs-contracts-lane
Acceptance: a dated watch note naming license status + quality bar vs generative meshes; no code.
Verification: none (research only)
Links: `.tmp/research/gen-flows-props-characters-locations-2026-11-20.md` §4
Resources: none

## Change

- Track: SuGaR (Inria custom license — verify text before commercial use),
  2DGS + GOF (no detectable license — unusable until clarified), Postshot
  commercial (external-only).
- Quality bar: meshing assumes trained multi-view-consistent splats;
  IDOL-style single-view `.ply` is out of scope (blobs, not assets).

## Acceptance detail

- Build only if (a) a license clears AND (b) captured-scene demand exists
  AND (c) generative meshes fail the asset. Default: stays a watch item.


## Outcome (docs-contracts-lane, 2026-12-06)

Dated watch note written: `.tmp/research/mesh-from-splat-watch-2026-12-06.md`
(main checkout, gitignored scratch). License re-check 2026-12-06 via raw
fetches: **2DGS is a CORRECTION** — its LICENSE.md carries the Inria/MPII
gaussian-splatting non-commercial license (research-only; commercial use needs
Inria consent), so it is NOT license-free as the 2026-11-20 note implied;
**GOF still has no license file** (LICENSE/LICENSE.md 404); **SuGaR license
text UNVERIFIED this date** (404 on LICENSE/LICENSE.md from main and master;
GitHub REST rate-limited unauthenticated) — the "verify text before commercial
use" rule stands. Quality bar unchanged (multi-view-consistent splats only;
single-view .ply out of scope). Verdict: stays a watch item; build condition
(a) is unmet for all three.

Gates: doc-only; `bun run audit:plan-refs` + `bun run plan:index:check`
PASS (~0.2 s each).

Risks: SuGaR license location unverified; re-check at next epic review.
