# EPIC: Mesh integration and external routing

Status: in progress
Priority: P2
Owner: unassigned
Research: `.tmp/research/media-transport-federation-2026-11-20.md`,
`.tmp/research/gen-flows-props-characters-locations-2026-11-20.md`

## Scope

honkbox as an opt-in mesh **client** for chat/embeddings, with truthful external
provider advertisement and bounded fallback policy. The reverse direction
(honkbox as a mesh federated provider) is tracked as a mesh-lane assessment and
is not a honkbox runtime feature by default.

## Tickets

- `TASK-mesh-capability-advertisement.md` — done: external provider flags (P1).
- `TASK-mesh-client-spike.md` — done: chat-only upstream proxy (P2).
- `TASK-mesh-provider-discovery.md` — done: bounded `/mesh/v1/models` cache (P2).
- `TASK-reroute-policy.md` — done: retries/fallbacks/cooldowns, fail-closed (P2).
- `TASK-proxy-stream-safety.md` — done: one connection/request, SSE, cancel (P2).
- `TASK-external-api-catalog-links.md` — done: RFC 8631/9727 links (P3).
- `TASK-honkbox-federated-provider-assessment.md` — done: mesh-lane, likely non-feature (P3).
- `TASK-mesh-provider-manifest-readonly.md` — candidate child: it carries
  **no** `Epic:` header, so it is listed here as a candidate only and is not
  silently reassigned (P2, done).

## Acceptance

No default cloud fallback; private scopes and provider pins fail closed; a
remote turn holds no local GPU lease; `/v1/capabilities` is the canonical source
for external-provider state.

## Verification

`bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run lint:rs`;
mesh stub only, no live network.

## Non-goals

Mesh identity/keypair storage, payment settlement, MCP surface in honkbox, and
default provider plugins inside honkbox.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 9 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
