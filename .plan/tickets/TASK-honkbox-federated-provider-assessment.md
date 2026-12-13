# TASK: Federated provider assessment (mesh lane)

Status: done (2026-12-08)
Priority: P3
Epic: epic-mesh-integration
Owner: mesh lane
Acceptance: a recorded decision on whether a mesh-side plugin should register honkbox as an OpenAI-compatible inference provider; no honkbox runtime change without a named consumer.
Verification: documentation decision review; no honkbox code gate
Links: `.tmp/research/ReviewedMesh-FederatedProvider.md`
Resources: none (cross-app assessment)

## Change

- Mesh plugin manifest would declare `openai_http(http://honkbox:8080/v1)` in
  its `inference` section; mesh owns the data plane, plugin owns lifecycle.
- Virtual-model ids map to honkbox slugs; endpoint health is separate from
  plugin health; private scopes still fail closed.
- Default verdict: **non-feature for honkbox**; honkbox-side mesh client tickets
  are the active path.

## Acceptance detail

Decision is recorded in the mesh lane; honkbox gains no plugin host, SDK, or ABI.

## Decision (recorded 2026-12-08)

**Verdict: non-feature for honkbox.** A mesh-side plugin registering
honkbox as an OpenAI-compatible inference provider needs nothing inside
honkbox, and honkbox must not grow a plugin host, SDK, or ABI to support
it.

- The plugin's manifest declares `openai_http(http://honkbox:8080/v1)` in
  its `inference` section **externally** (mesh side); honkbox serves the
  same plain `/v1` surface it already serves. Virtual-model ids map to
  honkbox slugs by the plugin's own mapping; honkbox adds no mapping code.
- Endpoint health stays separate from plugin health: honkbox `GET /v1/health`
  answers honkbox's own state; the mesh/plugin lifecycle is the plugin's
  and the mesh's concern.
- Private scopes stay fail-closed. Any request the plugin forwards is
  authenticated exactly like any other caller; there is no plugin
  identity, bypass, or elevated scope on the honkbox side (the mesh
  upstream trust boundary is documented in `crates/server/src/mesh.rs:1-36`;
  caller-supplied credentials are never forwarded, and the only secret
  honkbox emits upstream is the configured per-upstream bearer token).
- The active honkbox-side path remains the mesh client/reroute tickets
  (`TASK-mesh-client-spike`, `TASK-proxy-stream-safety`,
  `TASK-reroute-policy`): honkbox acting as a client of mesh-compatible
  upstreams, not being hosted by one.

Sources consulted: the ticket's own mesh-lane draft; the federation
auth/identity decision directions on master
(the docs/federation-api-decisions-2026-12-08 branch work: accepted
LAN/tailnet/public auth tiers, typed-shim-only boundary — raw proxying
refused); `crates/server/src/mesh.rs` (upstream hop trust boundary,
header stripping, stream rules). No
`.tmp/research/ReviewedMesh-FederatedProvider.md` file exists yet, so no
review citation is claimed.

Runtime change: none, and none is planned without a named consumer.

## Outcome

Done 2026-12-08 (lane `feat/consumer-contracts-2026-12-08`). Decision
recorded above: honkbox is a non-feature target for the federated-provider
plugin — no plugin host, SDK, or ABI on the honkbox side; external plugins
register `openai_http(http://honkbox:8080/v1)` themselves while private
scopes stay fail-closed and endpoint health stays separate from plugin
health; the mesh client/reroute ticket line remains the active path.
Zero product code, zero route/DTO change. Gates:
`bun run plan:index:validate` EXIT 0, `bun run plan:index` +
`plan:index:check` EXIT 0, `bun run audit:plan-refs` EXIT 0,
`git diff --check` EXIT 0.
