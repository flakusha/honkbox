# TASK: decide remote-execution shim boundaries

Status: proposed
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a dated decision record gives AI Horde worker-protocol shims, remote ComfyUI `/prompt`+`/ws` shims, and honkbox's typed seams an explicit verdict each, with auth, SSRF, idempotency, artifact, and admission boundaries stated; it names at most one follow-up slice per accepted protocol and implements no shim.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-remote-execution-shim-boundary-decision.md`; `giwt plan check-links`; `rg -n '/prompt|/ws|/interrupt' crates/server/src/routes/apps.rs` confirms no raw ComfyUI proxy exists.
Links: `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:109`; `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:68`; `.tmp/research/federation-ai-horde-shim-protocol-2026-12-05.md:24-32,34-42`; `.tmp/research/federation-comfyui-remote-execution-contract-2026-12-05.md:30-36,38-49`; `TASK-api-compat-matrix.md` (rejected shim rows, different scope); `TASK-comfyui-serve-compat-spike.md` (local typed-seam verdict, done); `TASK-honkbox-federated-provider-assessment.md` (mesh-plugin verdict, different axis).
Resources: doc-only decision; no network probe, no provider credentials, no runtime or provider code.

## Change

- Ground the current seams: honkbox exposes typed `/comfyui/*` reads and `POST /v1/jobs/comfyui` with no raw `/prompt`, `/ws`, `/interrupt`, or node-graph proxy, and validates its upstream as loopback-only (`crates/server/src/routes/apps.rs:1-9,329-382`); mesh reroute is a typed header/body seam with bounded attempts and named 400/409/502 outcomes (`crates/server/src/routes/mesh.rs:153-171`). Both remain authoritative for admission and artifacts.
- Record the Horde worker-protocol requirements the research actually establishes: API-key style auth on pop/submit, job-TTL deadlines, pop-UUID identity, dedupe on re-delivery/retry, and base64 or R2 result transport (`federation-ai-horde-shim-protocol-2026-12-05.md:24-32`); keep the unresolved items (exact headers, text payload mapping, source_processing/LoRA mapping, R2 credentials, multi-id reporting) as explicit decision constraints, not as implementation promises (`:34-42`).
- Record the remote-ComfyUI boundary: driving a non-local ComfyUI breaks today's loopback assumption and needs explicit auth, SSRF-safe URL policy, and a stronger upstream identity; direct `/prompt`+`/ws` bypasses honkbox admission/artifact policy whereas the typed seam owns them (`federation-comfyui-remote-execution-contract-2026-12-05.md:38-49`). Default verdict: typed seams stay authoritative; remote ComfyUI is adapter-behind-flag at most; no raw proxy in any verdict.
- State the boundary rules regardless of verdict: no caller-credential forwarding; distinct per-worker credential with secret hygiene; SSRF-safe scheme/host allowlist with no redirects and no arbitrary URL; pop UUID → local job id idempotency so submit retries cannot double-generate; declared-output-only artifacts under existing byte caps and the artifact registry; honkbox admission (GPU/CPU lease, queue) remains authoritative; failures map to existing named 400/409/501/502 outcomes without new wire codes.
- Pick one verdict per protocol (accept thin shim / adapter-behind-flag / refuse) and name at most one smallest follow-up ticket per accepted verdict. Do not reopen `TASK-comfyui-serve-compat-spike.md`, `TASK-honkbox-federated-provider-assessment.md`, or the rejected rows of `TASK-api-compat-matrix.md`.

## Acceptance criteria

- [ ] The record is dated and states one verdict each for AI Horde worker pop/submit, remote ComfyUI `/prompt`+`/ws`, and honkbox typed seams, with a rationale grounded in the code anchors above.
- [ ] It states explicit boundaries for auth, SSRF, idempotency, artifacts, admission, and error mapping; none is left as "to decide later" without an owner or trigger.
- [ ] It names at most one follow-up slice per accepted verdict and no follow-up for a refused verdict.
- [ ] It confirms no raw ComfyUI proxy or credential-forwarding path is introduced, and that honkbox typed seams remain the accepted local path.
- [ ] No route, DTO, provider module, config key, or runtime behavior change lands in this ticket.

## Caveats

- A Horde submission's pop id is the only stable identity today; without a local mapping, retry-safe submit cannot be claimed.
- Remote ComfyUI has no default upstream auth and may emit multiple outputs; do not assume history polling or single-artifact completeness.
- "Remote execution" here is model-serving mesh/worker protocol, not social federation; keep the two vocabularies distinct.

## Non-goals

- No AI Horde SDK/worker implementation, no ComfyUI `/prompt`+`/ws` proxy, no new mesh plugin host or ABI.
- No local ComfyUI serve-compat re-spike (`TASK-comfyui-serve-compat-spike.md` is done), no generic OpenAI shim expansion (`TASK-api-compat-matrix.md`).
- No live-network validation or credential handling in this ticket.
