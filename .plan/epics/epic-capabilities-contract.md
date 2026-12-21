# EPIC: Truthful capabilities and version contract

Status: in progress
Priority: P0
Owner: unassigned
Research: `.tmp/research/model-identity-license-download-2026-11-25.md`,
`.tmp/research/media-integration-defaults-and-gaps-2026-11-24.md`,
`.tmp/research/master-next-items-while-ash-cooks-2026-11-24.md`,
`.tmp/research/determinism-extended-fields-2026-11-25.md`,
`.tmp/research/api-provisioning-extended-fields-2026-11-25.md`

## Scope

Client applications must be able to ask what honkbox can call instead of probing
routes or reading README. Add a server-wide capability/version surface derived
from compile features, runtime config, and catalog state — never from prose.
Keep the existing `/api/version` response byte-compatible.

## Tickets

- `TASK-support-doc-truth.md` — done: remove stale video/vision claims (P0).
- `FEAT-capabilities-api.md` — done: `GET /v1/capabilities` DTO + route + auth (P0).
- `TASK-capabilities-contract-test.md` — done: flag/route agreement test (P0).
- `TASK-api-version-policy.md` — done: when to bump `api_version` (P1).
- `TASK-truthful-reserved-capability-rows.md` — done: reserved `blender`/`3d` queue rows are capacity labels, not callable job kinds (P1).
- `BUG-openapi-embeddings-unlisted.md` — every mounted route appears in the generated OpenAPI document (P1, done).
- `FEAT-model-modality-advertisement.md` — done: model input/output modalities agree with the live catalog and capability flags (P2).
- `TASK-audiocpp-capabilities.md` — done: `features.audio_cpp` compile-probed flags and family lists (P2).
- `TASK-download-options-contract.md` — done: advertise only implemented provider/option support after its validator and staged commit contract land (P1).
- `TASK-model-provenance-contract.md` — done: advertise identity status/confidence/reason, component coverage and existing-license-gate policy results; never promote unknown to identified/licensed (P1).
- `TASK-admit-then-register-invariant.md` — done: admit-then-register invariant wave-1 follow-up.
- `TASK-determinism-profile-surface.md` — done: determinism profile surface wave-1 follow-up.
- `TASK-cancel-checkpoint-taxonomy.md` — done: cancel checkpoint taxonomy wave-1 follow-up.
- `TASK-api-compat-matrix.md` — done: API compat matrix wave-1 follow-up.

Remaining open children (re-checked 2026-12-20, ompwave-d epic-rows): none — both previously listed follow-ups (`TASK-cancel-checkpoint-taxonomy.md`, `TASK-determinism-profile-surface.md`) are done.

## Acceptance

Every advertised `true` flag has a usable route in that build; a 501 or missing
feature gate makes the flag `false`. `/v1/openapi.json` lists the new DTO.
Additive download/provenance blocks are derived from the same validators and
persisted registry verdicts clients consume: reserved providers/options are not
listed as supported, and ambiguous/unknown identity or policy is visible as such
rather than advertised as licensed or callable. `/v1/capabilities` remains behind
the existing read-scope auth hoop on both routers; advertising or omitting a
capability is never the authorization boundary, and negative-auth tests prove
no state or registry mutation.

## Verification

`bun run codegen:check`, `bun run test:server`, `cargo test --locked -p honkbox-server`,
`bun run lint:rs`; Salvo auth and rejected-request no-mutation fixtures.

## Non-goals

Duplicating the OpenAPI path list, semantic version negotiation, MCP tools, or
advertising capabilities merely because weights exist.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 16 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
