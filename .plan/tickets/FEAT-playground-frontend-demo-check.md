# FEAT: Playground frontend demo/check capabilities

Status: proposed
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a web-ui playground route exercises backend/API endpoints (image gen, 3D, LLM, audio) with live status, inputs, and artifact previews; capabilities advertised via `/v1/capabilities`.
Verification: `bun run test` (web-ui) + `bun run codegen:check`
Links: `.tmp/research/shaders-materials-uiux-asset-pipeline-2026-11-20.md`, `FEAT-capabilities-api.md`
Resources: per-test tmp dirs

## Change

- Add a `/playground` route in web-ui that renders capability cards from
  `/v1/capabilities` and lets operators run smoke checks against each backend.
- Reuse existing generated types (`packages/web-ui/src/gen/`); no hand edits.
- Show artifact previews (PNG/GLB/splat) via signed content URLs.
- Report pass/fail + latency per check; never stub missing backends.
- honkbox is an inference provider; model licensing is operator/company
  responsibility, not the app's.
