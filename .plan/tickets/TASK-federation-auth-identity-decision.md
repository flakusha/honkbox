# TASK: federation auth/identity/replay/rotation decision record

Status: done (2026-12-08)
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a dated decision record defines the honkbox-side federation auth/identity contract (deployment modes, peer identity source, credential form/rotation, replay expectations) and names the smallest follow-up code/docs slices; no silent unauthenticated mesh join and no caller-credential forwarding.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-federation-auth-identity-decision.md`; `giwt plan check-links` (when run in the owning lane)
Links: `.tmp/research/federation-auth-identity-contract-2026-12-05.md`; `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md` (trust/privacy open questions); `.tmp/research/federation-load-capacity-signal-2026-12-05.md`; `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§4 Federation)
Resources: read-only decision/research; no runtime auth/protocol implementation, no new network surface, no secrets

## Change

- Produce a bounded honkbox-side decision record for model-serving federation auth/identity, grounded in current code:
  - server boundary today: `none|bearer`, scoped keys, additive HS256/JWKS JWT arm, non-loopback+`auth=none` refusal, request-scope bearer verification (`crates/server/src/config/auth.rs:1-113,179-278`; `crates/server/src/salvo_middleware.rs:47-118`; `crates/server/src/routes/middleware.rs:144-225`; refusal enforced at `crates/server/src/main.rs:540-543`, check in `crates/server/src/config/auth.rs:184-203`).
  - mesh consumer today: static per-upstream `bearer_token` from config, redacted in Debug; proxy forwards only allowlisted headers and regenerates `user-agent`/`x-request-id`; no caller credential or `x-honkbox-*` forwarding; path-only same-origin target join; redirects disabled; no idle pool reuse (`crates/server/src/mesh.rs:11-95,160-387`; `crates/server/src/mesh/proxy.rs:31-153`).
  - mesh reroute today: reads `x-mesh-scope`/`x-mesh-target`/`x-mesh-exclude` as routing hints but forwards body bytes unchanged and never forwards caller credentials; cooldown is transport-failure only (`crates/server/src/routes/mesh.rs:1-11,45-261`; hint reads `:177-205`, body forward `:227-235`; `crates/server/src/mesh/policy.rs:81-171`).
- Decide per deployment mode (LAN/operator-trusted, tailnet/WG, public gateway) the minimum safe contract:
  - peer identity source (static scoped key, JWT claims like `sub`/`azp`/`aud`, or gateway-minted identity; no source-IP identity);
  - credential form (distinct per-peer scoped bearer/JWT; no shared global key for peers);
  - replay expectation (short-lived JWT/mTLS/gateway binding vs static bearer accepted risk for LAN-only);
  - rotation/reload behavior (what requires restart today vs a named follow-up if hot reload is needed).
- Name the smallest follow-up slices only if accepted by the decision (examples: docs for per-peer scope/audience convention, explicit "no dynamic join endpoint" contract, rotation runbook, optional JWT claim-to-peer-id mapping). Do not implement them here.

## Acceptance criteria

- [x] Decision record states a verdict/contract for LAN, tailnet/WG, and public-gateway modes, including peer identity source, credential form, replay posture, and rotation/restart expectation.
- [x] Record explicitly preserves current safety invariants: no caller-credential forwarding, path-only same-origin upstream join, redirects disabled, non-loopback `auth=none` refused unless explicit unsafe flag.
- [x] Record states that mesh has no registration/join endpoint and no implicit trust of model names/peer claims; any future join/control-plane is a separate explicit ticket.
- [x] Open questions from the research are resolved or marked with an owner/trigger: peer identity in honkbox vs gateway, per-peer quota identity from JWT claims vs coarse scopes, replay protection requirement for public mode, rotation without restart.
- [x] No route/config/runtime behavior changes land in this ticket.

## Caveats

- Security: static bearer has no request binding/replay protection; public exposure without gateway/mTLS/JWT lifetime bounds is unsafe.
- Identity confusion: model id/slug is not peer identity; JWT claims must not be trusted without configured issuer/audience/secret/JWKS checks.
- Rotation: config-stored upstream token/env-name indirection means restart/reload semantics must be explicit before operators rely on rotation.
- Observability: auth failures must remain named (401/403/missing scope) without leaking secrets or tokens.
- Rollback: any future enforcement tightening must be config-gated per deployment mode to preserve local trusted workflows.

## Non-goals

- No dynamic mesh join/registration endpoint.
- No mTLS implementation, token exchange service, or request-signing protocol in this ticket.
- No per-request content minimization/encryption redesign.
- No change to existing non-mesh API auth semantics beyond documenting the federation contract.

## Sources

- `.tmp/research/federation-auth-identity-contract-2026-12-05.md` (current boundary, gaps, mode recommendations, threats, open questions).
- `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md` (trust/privacy mapping constraints).
- `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§4 Federation).
- Code anchors: `crates/server/src/config/auth.rs:1-113,179-278`; `crates/server/src/salvo_middleware.rs:47-118`; `crates/server/src/routes/middleware.rs:144-225`; `crates/server/src/mesh.rs:11-95,160-387`; `crates/server/src/mesh/proxy.rs:31-153`; `crates/server/src/routes/mesh.rs:1-11,45-261`; `crates/server/src/mesh/policy.rs:81-171`; `crates/server/src/main.rs:540-543`.

## Decision Record (2026-12-08)

Accepted; full record at `docs/decisions/federation-auth-identity.md`
(re-verified against master `a6c91e68`; the refusal is enforced at
`main.rs:564` via `config/auth.rs:187-203`, superseding the `main.rs:540-543`
anchor above). Verdicts: LAN = static per-peer scoped bearer keys via
`[[auth.scopes]]`, no shared global peer key, restart rotation; tailnet/WG =
same plus optional pinned `iss`/`aud` scoped JWT, short-lived JWT preferred,
no proof-of-possession; public gateway = gateway-minted short-lived JWT
validated by the existing JWT arm, raw honkbox never exposed, signed-request
replay protection refused until a concrete trigger. All invariants preserved
(no caller-credential forwarding, path-only same-origin join, redirects
disabled, non-loopback `auth=none` refusal, no join/registration endpoint,
model names are not identity). Every research open question is resolved or
given an owner/trigger in the record. Domain boundary stated: this is
model-serving mesh identity, distinct from social federation (`loop-lore`).
Smallest follow-up: docs-only rotation runbook + `aud=mesh:<peer>`
convention in `docs/guide/operations.md`, triggered by the first real
multi-peer deployment. No code, config, or route change landed.

## Outcome

done (2026-12-08): decision record published in docs, acceptance criteria
all satisfied, zero runtime changes.

## Verification (2026-12-09)

Re-verified in this worktree against the current code (no cargo: doc-only
lane).

- Anchor audit: every `file:line` anchor cited by
  `docs/decisions/federation-auth-identity.md` and this ticket was checked
  in-place and resolves correctly. Two stale claims fixed in this commit:
  the rotation wording (env key and HS256 secret values are re-read per
  request and JWKS refreshes through a TTL cache per
  `crates/server/src/config/auth.rs:60-64` and
  `crates/server/src/routes/middleware.rs:171-176`; only config pins, arm
  toggles, and scope names need a restart) and the historical
  `main.rs:540-543` anchor already marked superseded by `main.rs:564`.
- Gates (bun only): `bun install --frozen-lockfile` 0; `bun run docs:check`
  0 (21 files, links ok); `bun run audit:plan-refs` 0; `bun run plan:index`
  0; `bun run plan:index:check` 0; `bun run plan:index:validate` 0;
  `git diff --check` 0. `bunx markdownlint-cli2` on the changed docs: exit
  1 with default-config MD013 line-length findings only (not a repo gate;
  lines not reflowed).
- No code, config, route, DTO, or generated `.plan/` artifact change;
  generated `.plan/` files left unstaged.
