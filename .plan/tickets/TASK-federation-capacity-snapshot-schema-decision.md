# TASK: federation peer-capacity snapshot schema decision

Status: done (2026-12-08)
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a dated decision record defines a minimal, read-only peer-capacity/load snapshot schema for model-serving federation, derived only from existing admission/queue/ledger signals; the schema is explicitly observational (no reservation/lease promise) and safe to expose without secrets or prompt data.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-federation-capacity-snapshot-schema-decision.md`; `giwt plan check-links` (when run in the owning lane)
Links: `.tmp/research/federation-load-capacity-signal-2026-12-05.md`; `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md`; `.tmp/research/federated-inference-honkbox-fit-2026-12-05.md`; `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§4 Federation)
Resources: read-only decision/research; no new endpoint/runtime behavior in this ticket

## Change

- Produce a bounded schema decision for a read-only peer-capacity snapshot, grounded in existing signals:
  - admission outcomes and wait/queue semantics (`crates/server/src/admission.rs:4-120,160-333`, outcomes `:160-209`, `RETRY_AFTER_HINT_SECS`, `queue_wait_secs`);
  - admission/queue knobs via `/v1/capabilities` (`crates/server/src/routes/capabilities.rs:452-471`; DTO `crates/api-types/src/api/capabilities.rs:43-60` has `queue` but NO resources/committed field), and capacity+committed estimates via the existing read-only `/v1/queue` surface (`crates/server/src/routes/queue.rs:46-103`, `LedgerResourceSnapshot`), sourced from `crates/residency/src/lib.rs:623-645,1283-1305` (`resource_snapshot()`);
  - mesh discovery freshness/observational model view (`crates/server/src/mesh_discovery.rs:1-30,74-170,325-377`, `now_ms` `:380-384`);
  - reroute currently has no load/capacity input (`crates/server/src/routes/mesh.rs:170-261`, handler `:164-261`; `crates/server/src/mesh/policy.rs:1-120`).
- Define the minimum schema fields and semantics (additive, versioned): `observed_at_ms`, `ttl_ms`, `fresh/stale`, per-kind accepting/degraded/rejecting state derived from admission, `queue_wait_secs`, `retry_after_secs`, coarse capacity/committed estimates labeled as estimates, and optional model/capability ids already safe to advertise.
- Decide placement boundary for the follow-up implementation: new read-only endpoint vs additive fold into existing capabilities/`/v1/queue`/mesh surfaces; decision must preserve "observation is not reservation" wording and freshness TTL rules.
- Define explicit non-claims: no device free-VRAM telemetry, no token/sec headroom, no request-count promise, no lease/reservation, no per-user/prompt data.

## Acceptance criteria

- [x] Decision record includes a versioned field table/example for the snapshot schema with required/optional fields and freshness/TTL rules.
- [x] Every field maps to an existing code-derived signal or is marked "not available/no claim"; no field requires new device telemetry.
- [x] Record states backpressure mapping (`no_wait`/`queue_full`/`queue_timeout`/`oversized`/stale discovery/unhealthy) to coarse peer-safe states and retry guidance.
- [x] Record picks a follow-up surface (new endpoint or additive existing surface) and names exactly one smallest implementation ticket/slice if accepted.
- [x] No endpoint/schema/runtime behavior changes land in this ticket.

## Caveats

- Observational only: a fresh "accepting" snapshot is not a lease; admission remains authoritative at request time (TOCTOU).
- Stale-state risk: long GPU jobs can outlive coarse TTLs; consumers must discard stale snapshots.
- Over-disclosure risk: do not expose prompts, tokens, paths, secrets, user ids, or precise internals beyond coarse admission/estimate signals.
- Mixed-modality saturation: per-kind state is required to avoid claiming whole-node availability when only one kind is free.
- Rollback/compat: additive schema versioning (`honkbox.mesh.load.v1` style) only; unknown fields ignored by consumers.

## Non-goals

- No scheduler/reservation protocol, no peer bidding, no automatic reroute-by-load implementation.
- No real GPU/VRAM free-memory telemetry or token/sec estimator.
- No auth/identity changes (covered separately by federation auth decision).
- No model-name mapping changes (covered by existing mapping/provenance tickets).

## Sources

- `.tmp/research/federation-load-capacity-signal-2026-12-05.md` (signals, proposed snapshot shape, backpressure mapping, open questions).
- `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§4 Federation).
- Code anchors: `crates/server/src/admission.rs:4-120,160-333`; `crates/server/src/routes/capabilities.rs:452-471`; `crates/api-types/src/api/capabilities.rs:43-60`; `crates/server/src/routes/queue.rs:46-103`; `crates/residency/src/lib.rs:623-645,1283-1305`; `crates/server/src/mesh_discovery.rs:1-30,74-170,325-377`; `crates/server/src/routes/mesh.rs:170-261`; `crates/server/src/mesh/policy.rs:1-120`.

## Decision Record (2026-12-08)

Accepted; full record at
`docs/decisions/federation-capacity-snapshot-schema.md` (re-verified against
master `a6c91e68`; corrected anchors: `queue_wait_secs` at
`admission.rs:73-75`, `RETRY_AFTER_HINT_SECS` at `:80`, capabilities
admission surface at `routes/capabilities.rs:340,485-499`, api-types
`queue` block at `capabilities.rs:473-504` (no resources/committed field),
ledger snapshot at `routes/queue.rs:53-67,106-119` +
`residency/lib.rs:614-645`, freshness at
`mesh_discovery.rs:85-141,379-384`). Schema `honkbox.mesh.load.v1` accepted:
versioned field table + example JSON with required/optional fields and
freshness/TTL rules; every field maps to a verified existing signal or is
marked not available (`instance_id`) / forbidden (free VRAM, tokens/sec,
lease, per-user data). Backpressure mapping (`no_wait`/`queue_full`/
`queue_timeout`/`oversized`/stale/unhealthy) stated with peer-safe states
and retry guidance. Follow-up surface: additive optional `load` field on the
existing `/mesh/v1/models` response (no new endpoint); one smallest slice
named (schema module + additive serialization + golden fixture; no reroute
policy change). Explicitly observational: "observation is not reservation".

## Outcome

done (2026-12-08): decision record published in docs, acceptance criteria
all satisfied, zero runtime changes.

## Verification (2026-12-09)

Re-verified in this worktree against the current code (no cargo: doc-only
lane).

- Anchor audit: every `file:line` anchor cited by
  `docs/decisions/federation-capacity-snapshot-schema.md` and this ticket
  was checked in-place and resolves correctly (`admission.rs:73-75/:80`,
  `routes/capabilities.rs:340,487-499`, api-types `capabilities.rs:470-505`
  with no resources/committed field in `QueueCapabilities`,
  `routes/queue.rs:53-67,106-119`, `residency/lib.rs:284-336,632-640,
  1272-1311`, `mesh_discovery.rs:87-141,379-384`). No stale anchors found.
- Gates (bun only): `bun install --frozen-lockfile` 0; `bun run docs:check`
  0 (21 files, links ok); `bun run audit:plan-refs` 0; `bun run plan:index`
  0; `bun run plan:index:check` 0; `bun run plan:index:validate` 0;
  `git diff --check` 0. `bunx markdownlint-cli2` on the changed docs: exit
  1 with default-config MD013 line-length findings only (not a repo gate;
  lines not reflowed).
- No code, config, route, DTO, or generated `.plan/` artifact change;
  generated `.plan/` files left unstaged.
