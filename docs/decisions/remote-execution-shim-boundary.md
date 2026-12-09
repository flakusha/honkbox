# Decision: remote-execution shim boundaries (2026-12-08)

Status: accepted (decision record; no shim implemented).
Ticket: `.plan/tickets/TASK-remote-execution-shim-boundary-decision.md`.
Grounding: `.tmp/research/federation-ai-horde-shim-protocol-2026-12-05.md`,
`.tmp/research/federation-comfyui-remote-execution-contract-2026-12-05.md`, and
code at master `a6c91e68`. Vocabulary note: "remote execution" here is
model-serving mesh/worker protocol, not social federation.

## Verified current surface

`crates/server/src/routes/apps.rs` exposes typed `/comfyui/*` reads and
`POST /v1/jobs/comfyui` only; its module docs state the deliberate absence of
a raw proxy (`crates/server/src/routes/apps.rs:1-9`), the upstream is
validated loopback-only (`:178` `loopback_only: true`), and the typed job handler
`POST /v1/jobs/comfyui` is declared at `:335-341`. Mesh reroute is a typed header/body seam with bounded
attempts and named 400/409/502 outcomes
(`crates/server/src/routes/mesh.rs:152-171,174-235`).

Machine check (2026-12-08, master `a6c91e68`):
`rg -n '/prompt|/ws|/interrupt' crates/server/src/routes/apps.rs` returns only
documentation comments stating these are deliberately absent — zero route,
handler, or proxy matches. No raw ComfyUI proxy exists.

## Verdicts

1. **AI Horde worker pop/submit shim: REFUSED.**
   Rationale: the research establishes pop/submit shapes and an API-key auth
   family, but leaves the load-bearing items unresolved — exact worker auth
   headers/scopes, text payload mapping into chat messages, R2 credential
   flow, multi-id/partial reporting, and restart-safe dedupe. Most
   critically, honkbox has no pop-UUID → local job id idempotency record, so
   retry-safe submit cannot be claimed; a shim would double-generate on
   retry. Accepting now would mean shipping guesses on an external wire
   protocol.
2. **Remote ComfyUI `/prompt` + `/ws`: REFUSED** (adapter-behind-flag at
   most, and only after the boundary conditions below are met by a new
   ticket). Rationale: driving a non-local ComfyUI breaks today's
   loopback-only upstream validation; default ComfyUI is unauthenticated and
   admin-powerful; direct `/prompt`+`/ws` bypasses honkbox admission and the
   artifact registry, and `GET /history` polling vs `/ws` semantics plus
   multi-output completeness are unresolved. The typed seam
   (`POST /v1/jobs/comfyui`) already owns admission, prompt_id derivation,
   declared-output-only artifact fetching, and named errors, so the raw path
   adds risk without adding a capability honkbox lacks.
3. **honkbox typed seams: ACCEPTED as the only supported path.**
   `/comfyui/*` reads and `POST /v1/jobs/comfyui` locally, and the typed
   mesh reroute seam for peers, stay authoritative for admission, artifacts,
   and error mapping. No follow-up needed — this is the implemented,
   tested state (serve-compat spike done; compat-matrix shim rows already
   rejected).

## Boundary rules (binding whenever any verdict above is revisited)

- **Auth:** no caller-credential forwarding ever; a worker/upstream shim
  uses a distinct per-worker credential with secret hygiene (env-only,
  redacted Debug), never a shared global key. Owner of the question "what
  exactly": a future shim ticket must state the credential form before any
  code.
- **SSRF:** scheme `http(s)` only, operator-configured allowlisted host,
  path-only same-origin join, redirects disabled, no arbitrary URL — the
  exact invariants of `crates/server/src/mesh/proxy.rs:31-52,66-109`. A
  remote-ComfyUI adapter ticket must keep or strengthen all of them and
  replace "loopback" with an explicit identity, not just reachability.
- **Idempotency:** any accepted protocol must map its stable external job id
  (Horde pop UUID, ComfyUI `prompt_id`) to a local job id with a persisted
  record so submit retries cannot double-generate; without that record the
  verdict is refusal, not "best effort".
- **Artifacts:** declared outputs only, under existing byte caps, stored in
  the honkbox artifact registry; no raw pass-through of upstream bytes.
- **Admission:** honkbox admission (GPU/CPU lease, queue) remains
  authoritative for every execution honkbox causes, local or shimmed.
- **Error mapping:** failures map to existing named 400/409/501/502
  envelopes; no new wire codes.

None of these boundaries is left open: each is either satisfied by the
accepted verdict as-is or is a precondition named above that a future
ticket must meet before the refusal can be reopened.
