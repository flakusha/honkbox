# TASK: strengthen the TS-side checks around the generated API artifacts

Status: done
Priority: P2
Epic: epic-capabilities-contract
Owner: ts-codegen-health
Acceptance: `packages/web-ui/src/gen-codegen.test.ts` pins invariants that
`codegen:check`/`bun run check` cannot see at `bun test` speed: the generated
document's structural completeness, `$ref` resolution across the document, and
the generated files' provenance header and dprint conformance — each added test
demonstrated against a mutated temp copy first.
Verification: `bun test --isolate packages/web-ui/src/gen-codegen.test.ts`,
`bun run test:unit`, `bun run format`, `bun run lint`, `bun run lint:padding`,
`bun run typecheck`, `bun run docs:api:check` (all bun/typedoc; no cargo)
Links: `packages/web-ui/src/gen-codegen.test.ts`, `packages/web-ui/src/gen/`,
`scripts/codegen-openapi-check.ts`, `scripts/docs-api-check.ts`,
`packages/web-ui/src/probe.test.ts`

## Problem

The only committed TS test over the generated artifacts
(`gen-codegen.test.ts`) asserted three content details of three schemas
(image-ops contract), and `probe.test.ts` pinned three routes' probeability.
A plausible regression in the committed `gen/` files would slip through
`bun test`: a truncated document missing `paths` or `components.schemas` (the
module import only guarantees valid JSON), a schema rename leaving a dangling
`$ref` (openapi.json is data — tsc never reads it), a hand-edited
`api-types.ts` losing the AUTO-GENERATED marker, or a raw unformatted ts-rs
export left unstaged in a worktree's working tree on 2026-12-09
(`codegen:check` formats the working tree only after the export step, so the
committed files' formatting is otherwise unpinned; the file was never
committed in that state).

## Inventory (2026-12-09, master e542a176)

- Pinned by tests: image-ops schema content (3 assertions);
  `GET /v1/capabilities`, `GET /v1/openapi.json`, `GET /v1/chat/websocket`,
  SSE/websocket probeability markers (`probe.test.ts`).
- Not pinned before this task: document structure (`openapi`/`info`/`paths`/
  `components.schemas`), `$ref` resolution, AUTO-GENERATED header, dprint
  conformance of the two gen files.
- Real schema/export relationship (measured, not assumed to be 1:1): the
  document defines 289 schemas, `api-types.ts` exports 278 types; 33 schemas
  have no same-named export (salvo-side DTOs, `honkbox.salvo_version.Version`)
  and 22 exports have no same-named schema (ts-rs helpers such as `JsonValue`,
  nested engine/train types). A blanket 1:1 test would be wrong, so no such
  test was added; `$ref` resolution is the drift check that holds for both
  sides.

## Change

- `packages/web-ui/src/gen-codegen.test.ts`: three new tests plus one
  provenance/formatting test — structural completeness of the 3.x document
  (server-form path keys), full `$ref` resolution against
  `components.schemas`, the AUTO-GENERATED header on `api-types.ts`, and a
  `bunx --no-install dprint check packages/web-ui/src/gen` run using the
  repo-pinned dprint 0.64.3 and `dprint.json` (~100 ms warm).

## Verification

- Negative controls (mutated temp copies, originals untouched):
  - structural: dropping `paths` fails the structure check
    (`NC1 structural on intact: true | on mutated: false`);
  - refs: adding `#/components/schemas/NoSuchSchema` reports
    `dangling: ["NoSuchSchema"]`;
  - dprint/header: a copy with the header replaced and one indent broken
    fails `dprint check` with a diff (`mutated exit=20`,
    `Found 1 not formatted file`), while the intact copies pass (`exit=0`).
- Gates in `tree/chore-ts-codegen-health-2026-12-09`: `bun install
  --frozen-lockfile` 0; targeted test 5 pass/0 fail (~0.1 s); `test:unit` 170
  pass/0 fail; `format` 0; `lint` 0; `lint:padding` 0; `typecheck` 0;
  `docs:api:check` 0 (typedoc only, no cargo step).
