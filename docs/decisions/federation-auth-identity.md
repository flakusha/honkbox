# Decision: federation auth, identity, replay, rotation (2026-12-08)

Status: accepted (decision record; no code change in this record).
Ticket: `.plan/tickets/TASK-federation-auth-identity-decision.md`.
Grounding: `.tmp/research/federation-auth-identity-contract-2026-12-05.md` and the
cited code at master `a6c91e68`. Domain boundary: this record covers
**model-serving mesh** transport identity only. Social federation
(activity-style accounts, follows, inboxes — the `loop-lore` domain) is a
different problem with different identity and moderation needs; its
vocabulary (instances, actors, federation join) deliberately does **not**
appear in the mesh contract below, and no mesh change here should be read as
a step toward social federation.

## Invariants preserved (all modes)

These hold today and this record forbids regressing them:

- **No caller-credential forwarding.** The proxy forwards only the
  allowlisted `accept` header, rewrites `user-agent`, and regenerates
  `x-request-id`; every credential header and every `x-honkbox-*` header is
  never copied (`crates/server/src/mesh.rs:91-101`, `:104-131`).
- **Path-only, same-origin upstream join.** A reroute target must resolve
  inside the configured upstream origin; redirects are disabled and no
  idle connection pool is reused (`crates/server/src/mesh/proxy.rs:31-52`,
  `:66-109`).
- **Non-loopback `auth=none` is refused** unless
  `--allow-unauthenticated-bind` is passed explicitly
  (`crates/server/src/config/auth.rs:187-203`, enforced at
  `crates/server/src/main.rs:564`).
- **No dynamic join/registration endpoint.** Mesh upstreams exist only as
  static `[[mesh.upstreams]]` config (`crates/server/src/mesh.rs:269-330`);
  there is no API by which a peer can register itself. Any future
  join/control-plane endpoint is a separate explicit ticket; this record
  pre-commits that it would require operator consent on both sides.
- **Model names are not identity.** A forwarded `model` string is routing
  payload, never a peer principal (`crates/server/src/routes/mesh.rs:193-205`).

## Verdict per deployment mode

| Mode | Peer identity source | Credential form | Replay posture | Rotation/restart |
| --- | --- | --- | --- | --- |
| LAN / operator-trusted | Static config pairing: the upstream *name* in `[[mesh.upstreams]]` is the consumer identity; the provider sees the credential, not a principal. No source-IP identity, ever. | Distinct per-peer scoped bearer key via `[[auth.scopes]]` (`crates/server/src/config/auth.rs:130-185`), minimal scopes (`read` plus the generate scope actually used). A shared global `HONKBOX_API_KEY` for all peers is **rejected**: one leaked key must not impersonate every peer. | Static bearer accepted as known risk; LAN trust is the boundary. No request binding. | Token VALUE lives in env and is re-read per request, so changing the value needs no restart (`crates/server/src/routes/middleware.rs:171-176`); changing which env var is named (`api_key_env` / per-scope env), or the granted scopes, is a config change + restart. |
| Tailnet / WireGuard | Same static pairing; the network layer is a transport boundary only, never an identity assertion. Optionally pin JWT `iss`/`aud` (convention `aud=mesh:<peer-name>`, config-only, no code). | Per-peer scoped bearer or scoped JWT with pinned issuer/audience using the existing additive JWT arm (`crates/server/src/config/auth.rs:66-113`, verification `crates/server/src/routes/middleware.rs:20-48`). | Short-lived JWT (`exp`/`nbf`/skew already enforced) preferred; static bearer tolerated for trusted operators. Proof-of-possession is **not** required at this tier. | Credential values rotate live: the HS256 secret env is re-read per request and JWKS keys refresh through a TTL cache (`crates/server/src/config/auth.rs:60-64`). Config pins (`iss`/`aud`, arm on/off) come from config resolved at startup: changing them = restart. |
| Public gateway | Gateway-minted identity: the front gateway terminates mTLS/OIDC and mints a short-lived JWT with pinned `iss`/`aud`/`scope`; honkbox validates it with the existing JWT arm (`crates/server/src/salvo_middleware.rs:46-118` fail-closed to 401/403). Raw honkbox must not be exposed directly. | Short-lived gateway-minted JWT inbound; consumer side keeps its static per-upstream bearer (or gateway-minted token) outbound. | Short-lived JWT lifetime is the replay bound; signed-request replay protection is **not** adopted (refused for now — see open questions). | Gateway controls token lifetime; honkbox-side rotation remains config+restart. |

Never allowed in any mode: identity inferred from source IP; shared global
peer key; honkbox-origin token exchange or mTLS termination inside honkbox.

## Open questions from the research — resolved or owned

| Question | Verdict | Owner / trigger |
| --- | --- | --- |
| Peer identity in honkbox vs gateway | LAN/tailnet: honkbox via static pairing + scoped credential. Public: gateway-owned, honkbox only validates claims. | Resolved by this record. |
| Per-peer quota identity from JWT claims vs coarse scopes | Coarse scopes now; claim-based (`sub`/`azp`) per-peer quota is deferred — it needs metering that does not exist. | honkbox maintainers; triggered if a public deployment actually needs per-peer quotas (then a metering ticket first). |
| Replay protection requirement for public mode | Short-lived gateway JWT is sufficient; signed-request protocols refused until a concrete replay incident or a compliance requirement appears. | honkbox maintainers; trigger: demonstrated replay on a public deployment. |
| Rotation without restart | Mostly solved today: credential VALUES rotate without restart (env key and HS256 secret re-read per request, JWKS via TTL cache); what still needs a restart is a config change (pins, arm toggles, scope names). Full config hot-reload is a named follow-up, not a silent promise. | Follow-up slice below. |

## Follow-up slice (one, smallest)

Docs only, no code: a rotation runbook section in
`docs/guide/operations.md` stating the exact per-peer credential rotation
steps and restart expectation, plus the `aud=mesh:<peer>` scope/audience
convention for tailnet deployments. Triggered when the first real
multi-peer deployment ships; not filed until then.
