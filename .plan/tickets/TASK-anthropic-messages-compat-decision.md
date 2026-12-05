# TASK: Anthropic `/v1/messages` compat decision

Status: proposed
Priority: P3
Epic: none
Owner: unassigned
Acceptance: a dated decision record gives Anthropic-style `POST /v1/messages` (request/stream/tool-use/error shape) an explicit verdict — accept (thin adapter), adapter-behind-flag, or refuse — against honkbox's native/OpenAI chat path; if accepted, it names exactly one follow-up thin-adapter ticket/slice and no broad Anthropic mirror.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-anthropic-messages-compat-decision.md`; `giwt plan check-links` (when run in the owning lane)
Links: `.tmp/research/api-request-formats-schemas-2026-12-05.md`; `.tmp/research/api-endpoints-inventory-2026-12-05.md`; `crates/server/src/salvo_routes/specials.rs:315` (OpenAI chat route); `crates/server/src/salvo_routes/models_runtime.rs:122` (models); `crates/server/src/salvo_routes/generation.rs:27,33` (embeddings/images); `crates/server/src/salvo_routes/specials.rs:317-318` (audio transcribe/translate); `crates/server/src/salvo_routes/tools_audio.rs:24` (speech); `crates/api-types/src/api/chat_openai.rs` (OpenAI chat DTO)
Resources: read-only decision/research; no route/DTO/runtime implementation, no GPU, no server runs

## Change

- Decision spike: record accept / adapter-behind-flag / refuse for Anthropic-style `POST /v1/messages` against honkbox's existing native/OpenAI chat path. The decision must compare request shape, streaming event shape, tool-use/tool-result shape, and error shape (not just endpoint name).
- Ground in current code absence: no `/v1/messages` route and no Anthropic request/response DTO in `crates/server/src/salvo_routes/` or `crates/api-types/src/api/` (rg-confirmed; no `anthropic`/`messages` compat surface). Existing OpenAI-compat surfaces to map against: `POST /v1/chat/completions` (SSE, `OpenAiChatRequest`), `GET /v1/models`, `POST /v1/embeddings`, `POST /v1/images/generations|edits`, `POST /v1/audio/transcriptions|translations|speech`.
- If accepted, define the narrowest adapter boundary: translate Anthropic messages request/stream/tool-use/errors into the existing native/OpenAI chat execution path; no new inference engine, no prompt-layout/cache semantic changes, no provider-specific model naming. Name exactly one follow-up thin-adapter ticket only.
- If refused (or deferred), name the unsupported surface/error class and the client migration guidance (use OpenAI-compat `/v1/chat/completions` or native honkbox route).

## Acceptance criteria

- [ ] Decision record states a verdict (accept / adapter-behind-flag / refuse) with rationale covering request, streaming, tool-use, and error-shape compatibility.
- [ ] The record maps the minimum Anthropic `/v1/messages` surface to concrete honkbox OpenAI/native chat code paths and names gaps that would require semantic translation.
- [ ] Code-grounding confirms absence of Anthropic `/v1/messages` route/DTO and lists the existing OpenAI-compat surfaces named above.
- [ ] No route, DTO, capability, or runtime behavior changes land in this ticket.
- [ ] If accepted, exactly one follow-up thin-adapter ticket/slice is named with explicit non-goals (no broad Anthropic API mirror, no embeddings/images/audio/messages-batch parity claim).

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

- Security/validation: an adapter would accept a new untrusted wire format; field mapping must be strict/allowlisted (no silent passthrough of unknown Anthropic fields into native execution) to avoid confused parsing or privilege/feature escalation.
- Streaming/partial failure: Anthropic SSE/event semantics differ from OpenAI chat-completions deltas; a thin adapter must define error-midstream behavior and must not emit malformed mixed-format events.
- Tool-use semantics: tool-result/tool-use block ordering and ids are protocol-sensitive; lossy mapping can corrupt agent loops. Decision must call out this as a blocking compatibility risk unless proven equivalent.
- Idempotency/observability: adapter must preserve request correlation/log fields and not duplicate side effects on client retry; refusal/unsupported-feature errors must be named and machine-readable.
- Rollback: adapter-behind-flag is the only acceptable rollout shape if accepted (easy disable without removing OpenAI/native paths).

## Non-goals

- No Anthropic `/v1/messages` runtime implementation in this ticket.
- No broad Anthropic API mirror (messages batches, files, models, admin, prompt caching headers beyond what maps cleanly, etc.).
- No changes to existing OpenAI `/v1/chat/completions`, embeddings, images, audio, or native routes.
- No claim of Claude model/provider compatibility; honkbox serves local/attached backends only.


git issue: f97d335
