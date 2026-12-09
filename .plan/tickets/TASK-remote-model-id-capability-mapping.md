# TASK: remote model id / capability mapping decision

Status: done (2026-12-08)
Priority: P3
Epic: none
Owner: unassigned
Acceptance: a dated decision record defines the cross-peer model-id/capability mapping contract (or a named refusal) covering `canonical_id`, explicit `remote_bindings[] {peer,remote_id,...}`, capability-normalized eligibility, digest/provenance, and leakage/opt-in rules; if accepted, it names one follow-up implementation slice only.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-remote-model-id-capability-mapping.md`; `giwt plan check-links` (when run in the owning lane)
Links: `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md` §2-§5; `crates/server/src/routes/mesh.rs:213-290`; `crates/server/src/mesh_discovery.rs:40-117,257-440`; `crates/server/src/backends.rs` (local slug resolution only; no remote mapping seam)
Resources: read-only decision/research; no runtime implementation, no GPU, no server runs, no route or DTO change

## Change

- Produce a deep-research/decision ticket (no runtime impl). Decide the cross-peer model-id/capability mapping contract, with an explicit verdict per seam: native mapping contract, attached/adapter seam, or named refusal.
- Contract surface to decide (all must be addressed in the decision record):
  - `canonical_id`: whether honkbox defines a canonical model identity independent of a peer's local slug/id, and what its grammar/source of truth is.
  - explicit `remote_bindings[] {peer, remote_id, ...}`: operator-declared per-peer binding shape (not auto-inferred), including how it composes with local aliases and which side owns normalization.
  - capability-normalized eligibility: how a remote candidate is considered eligible for a request (capability match first; name/id match second) so routing never forwards by string coincidence alone.
  - digest/provenance: whether/which digest or provenance attestation is required before a remote id is treated as the "same" model; what happens when absent.
  - leakage/opt-in rules: which model ids/aliases/capability details are advertised across peers, default-deny vs opt-in, and what metadata must not leak.
- Ground the decision in current code gaps: mesh reroute forwards the request model unchanged (`crates/server/src/routes/mesh.rs:213-290`); mesh discovery is observational string dedupe only, not an identity contract (`crates/server/src/mesh_discovery.rs:40-117,257-440`); backend resolution is local-slug-only with no remote mapping seam (`crates/server/src/backends.rs`).
- If accepted, file exactly one follow-up implementation slice (named, scoped) and link it; do not implement mapping in this ticket.

## Acceptance criteria

- [x] Decision record gives each seam (`canonical_id`, `remote_bindings[]`, capability-normalized eligibility, digest/provenance, leakage/opt-in) a verdict with rationale and a named follow-up or refusal.
- [x] The record states that no implicit remote-id-to-local-slug mapping occurs and that string equality alone is insufficient for cross-peer routing.
- [x] Code-gap grounding cites the three named source locations and the research doc sections.
- [x] No route, DTO, config, mesh routing, or capability behavior changes land in this ticket.
- [x] If accepted, exactly one follow-up implementation slice is named; if refused, the refusal error/contract boundary is named.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

- Security/authorization/leakage: cross-peer model names and capability metadata are sensitive topology hints; default must be opt-in/least-disclosure. A wrong mapping is a routing/confused-deputy risk (request sent to a peer/model the operator did not authorize).
- TOCTOU/stale state: peer capability/model advertisements can change between discovery and reroute; the decision must define freshness/validation at route time (not discovery-time only).
- Partial failure/rollback: mapping config must be reject-on-invalid (no half-applied binding table) and safe to roll back by removing the binding; no silent fallback to string-equal routing.
- Parallelism/data races: discovery updates and route lookups run concurrently; any future binding table must be atomically swapped/read-only.
- Idempotency/observability: reroute decisions must be explainable (which binding/capability rule matched, or why refused) without logging secrets or full prompt content.

## Non-goals

- No runtime implementation of remote bindings or reroute rewriting in this ticket.
- No automatic peer-trust, model auto-adoption, or silent name canonicalization.
- No change to local alias resolution semantics (covered by `FEAT-local-model-alias-provision.md`).
- No mesh transport/auth redesign beyond what the mapping contract requires to state.

## Decision Record (2026-12-08)

Accepted; full record at
`docs/decisions/remote-model-id-capability-mapping.md` (verified against
master `a6c91e68`). Core statement: no implicit remote-id-to-local-slug
mapping occurs and string equality alone is insufficient for cross-peer
routing. Verdict per seam: `canonical_id` ACCEPT (= registry slug,
`<kind>:<posix-relative-path>` grammar, registry scan as source of truth);
`remote_bindings[] {peer, remote_id}` ACCEPT (operator-declared only,
reject-on-invalid, removal = rollback); capability-normalized eligibility
ACCEPT (capability match first, name match second, ambiguous mapping is a
named 4xx, never silent fallback); digest/provenance ACCEPT as optional and
never fabricated (required only when the request pins one); leakage/opt-in
ACCEPT (default least-disclosure, per-binding opt-in for cross-peer
advertisement, no paths/bytes/license/lineage leakage, explainable reroute
decisions without secrets). Freshness checked at route time, not discovery
time only. Code-gap grounding verified: reroute forwards `model` unchanged
(`routes/mesh.rs:193-205`, forward loop `:224-235`); discovery is
observational string dedupe (`mesh_discovery.rs:40-117,257-377`); backends
resolve local slugs only, loud exit on unknown
(`backends.rs:61-91,172-260`). One follow-up slice named (not filed yet):
operator-declared remote bindings config schema/validation with
capability-check eligibility wiring and fixture tests; no reroute rewrite
in that slice.

## Outcome

done (2026-12-08): decision record published in docs, acceptance criteria
all satisfied, doc-only change.

## Verification (2026-12-09)

Re-verified in this worktree against the current code (no cargo: doc-only
lane).

- Anchor audit: every `file:line` anchor cited by
  `docs/decisions/remote-model-id-capability-mapping.md` and this ticket
  was checked in-place and resolves correctly (`routes/mesh.rs:193-205,
  224-235`, `mesh_discovery.rs:30-117,257-377,85-141`,
  `backends.rs:61-91,172-260`). No stale anchors found.
- Gates (bun only): `bun install --frozen-lockfile` 0; `bun run docs:check`
  0 (21 files, links ok); `bun run audit:plan-refs` 0; `bun run plan:index`
  0; `bun run plan:index:check` 0; `bun run plan:index:validate` 0;
  `git diff --check` 0. `bunx markdownlint-cli2` on the changed docs: exit
  1 with default-config MD013 line-length findings only (not a repo gate;
  lines not reflowed).
- No code, config, route, DTO, or generated `.plan/` artifact change;
  generated `.plan/` files left unstaged.

git issue: 5f52c00
