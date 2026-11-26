# FEAT: CadQuery / build123d exact CAD (post-OpenSCAD)

Status: proposed
Priority: P3
Epic: epic-external-tools
Owner: unassigned
Acceptance: named STEP/BREP consumer + fixture exists before implementation; no new ticket until then.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/dcc-additional-applications-honkbox-2026-11-25.md`, `.tmp/research/dcc-review-round-2-scope-2026-11-27.md`
Resources: per-test tmp dirs

## Change

- Candidate after OpenSCAD; requires a named STEP/BREP consumer and fixture.
- Do not advertise in capabilities until adapter + consumer land.
- honkbox is an inference provider; model/tool licensing is operator/company
  responsibility, not the app's.
