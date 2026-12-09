# FEAT: Playground frontend demo/check capabilities

Status: done (2026-12-08)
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

## Outcome (web-playground-checks, 2026-12-08)

Implemented entirely in TypeScript/Bun — zero Rust/DTO changes, `gen/`
files untouched.

- `packages/web-ui/src/playground-checks.ts` (NEW): fail-closed
capability cards for LLM chat (`capabilities.tools`), image generation
(`capabilities.formats.write`), 3D (`features.blender` /
`features.openscad`), audio (`features.audio_cpp.built` + families). A
false/absent flag marks the card unavailable with the truthful
capability reason and its runner is never invoked — no stubs. Bounded
smoke checks (POST /v1/chat max_tokens=1, POST /v1/images/generations
512x512 n=1, GET /v1/external-tools, GET /v1/audio/voices) report
deterministic pass/fail + HTTP status + latency (performance.now()) +
server error envelope detail. Artifact preview: ULID + safe-name
validated /v1/jobs/{id}/content/{name} paths (PNG inline img; GLB/splat
as safe download links, never executed), optional short-lived signed
URLs minted via POST /v1/content-urls when
`capabilities.signed_urls.enabled`. Operator licensing note rendered on
the panel.
- `packages/web-ui/src/main.ts`: /name and #/name hash routing selects
  the same surface as the tab buttons (reload + deep-link safe, chat
default); existing tabs preserved.
- `packages/web-ui/src/playground.ts`: mounts the checks/preview panel
  below the existing catalog selection, chat composer and image recipe
controls, all preserved.
- `packages/web-ui/src/playground.test.ts` (NEW): 17 tests — card
derivation (all/partial/none enabled), smoke-check pass+latency with
injected fetch+clock doubles, honest 501/network failures, endpoints
per backend, ULID/traversal rejection for PNG/GLB/splat descriptors,
signed-URL minting, malformed/HTTP-error capabilities payloads,
routeFromHash mapping.

Gates (all after last edit): `bun test --isolate
packages/web-ui/src/playground.test.ts` EXIT 0 (17 pass / 0 fail);
`bun run test:unit` EXIT 0 (183 pass / 0 fail across 18 files);
`bun run typecheck` EXIT 0; `bun run lint` EXIT 0; `bun run format`
(dprint check) EXIT 0; `bun run lint:padding` EXIT 0 (0 sites); `bun
run size` EXIT 0 (both new TS files under budget; 143 offenders are
all pre-existing Rust files, untouched); `git diff --check` EXIT 0.
`bun run codegen:check` skipped only because zero Rust/DTO files were
touched and the box is busy with other lanes.

## Review (2026-12-09)

Independent review found three real defects, fixed at the root cause in
`playground-checks.ts` with regression tests in `playground.test.ts`
(21 tests total):

1. Fail-closed hole: a malformed-but-object capabilities payload
   (`{"features":{}}`) threw in `backendCards` (`caps.formats.write` on
   absent `formats`) — cards now derive with optional chaining and an
   empty payload disables every card instead of crashing the mount.
2. Smoke checks had no timeout, contradicting the "bounded" claim; a
   hung request left the card stuck at "running…". `runCheck` now
   passes an `AbortSignal` (15 s default) and reports
   `timed out after N ms`.
3. Minted signed URLs were used unvalidated in `img.src`/`a.href`; a
   `javascript:` or protocol-relative URL from a compromised server
   could execute on click. New `safeUrl()` allows only
   same-origin-relative or http(s) URLs; `mintSignedUrl` returns null
   otherwise (panel falls back to the validated content URL).

No other claim/code mismatch found: no `innerHTML` with dynamic data,
content paths ULID+safe-name validated, `gen/` untouched, routing
malformed-hash safe.

Gates (all in the worktree, exit codes): `bun install
--frozen-lockfile` 0; `bun test --isolate
packages/web-ui/src/playground.test.ts` 0 (21 pass / 0 fail); `bun run
test:unit` 0 (187 pass / 0 fail, 18 files); `bun run typecheck` 0;
`bun run lint` 0; `bun run format` 0 (after dprint fmt on the two
changed files); `bun run lint:padding` 0 (0 sites); `bun run
docs:check` 0; `git diff --check` 0. Cargo and codegen gates were NOT
run (no Rust/DTO files touched; cargo lanes owned by siblings).
