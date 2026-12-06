# TASK: Anthropic `/v1/messages` compat decision

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-06; decision section in this file)
Priority: P3
Epic: none
Owner: compat-decisions-lane
Acceptance: a dated decision record gives Anthropic-style `POST /v1/messages` (request/stream/tool-use/error shape) an explicit verdict — accept (thin adapter), adapter-behind-flag, or refuse — against honkbox's native/OpenAI chat path; if accepted, it names exactly one follow-up thin-adapter ticket/slice and no broad Anthropic mirror.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-anthropic-messages-compat-decision.md`; `giwt plan check-links` (when run in the owning lane)
Links: `.tmp/research/api-request-formats-schemas-2026-12-05.md`; `.tmp/research/api-endpoints-inventory-2026-12-05.md`; `crates/server/src/salvo_routes/specials.rs:315` (OpenAI chat route); `crates/server/src/salvo_routes/models_runtime.rs:122` (models); `crates/server/src/salvo_routes/generation.rs:27,33` (embeddings/images); `crates/server/src/salvo_routes/specials.rs:317-318` (audio transcribe/translate); `crates/server/src/salvo_routes/tools_audio.rs:24` (speech); `crates/api-types/src/api/chat_openai.rs` (OpenAI chat DTO)
Resources: read-only decision/research; no route/DTO/runtime implementation, no GPU, no server runs

## Decision (2026-12-06)

Verdict: **refuse** `POST /v1/messages`. No adapter, not behind a flag.
Clients use `POST /v1/chat/completions` (OpenAI shape) or native
`POST /v1/chat`. The decision is revisited by a new ticket if a real
consumer appears.

### Code grounding (master `4de2bc53`, read, not executed)

- No `/v1/messages` route and no Anthropic DTO:
  `rg -n '/v1/messages|anthropic' crates/` -> no matches.
- The OpenAI-compat surfaces an adapter would translate into:
  `v1/chat/completions` (`crates/server/src/salvo_routes/specials.rs:344`,
  DTO `OpenAiChatRequest` in `crates/api-types/src/api/chat_openai.rs`),
  `/v1/models` (`crates/server/src/salvo_routes/models_runtime.rs:122`),
  embeddings and images (`crates/server/src/salvo_routes/generation.rs`),
  transcriptions and translations (`specials.rs:347-348`), speech
  (`crates/server/src/salvo_routes/tools_audio.rs:24`).

### Shape by shape

| Surface | Anthropic `/v1/messages` | honkbox today | Gap needing translation |
| --- | --- | --- | --- |
| Request | top-level `system` string, required `max_tokens`, block content | system is a `messages[]` turn, `max_tokens` optional (`OpenAiChatRequest`) | field rename and a required-field rule |
| Streaming | typed `message_start` / `content_block_delta` / `message_stop` events | `chat.completion.chunk` frames ending in `data: [DONE]` (`crates/server/src/routes/openai_stream.rs`) | a second event grammar, including a mid-stream error frame of its own |
| Tool use | `tool_use` / `tool_result` blocks with ids | `tools` + `tool_calls`, at most one call per turn, `tool_choice` clamped to `auto` (`OpenAiChatRequest` doc) | lossy id and ordering map; the one-call cap has no equivalent |
| Errors | `overloaded_error` and friends on a `{"type":"error"}` body | `OpenAiError` with a status-derived `type` (`OpenAiError::new`) | different body and type vocabulary |

### Why refuse

- Tool use is the blocking risk: a lossy id or ordering map corrupts agent
  loops, and the one-call-per-turn cap cannot be expressed honestly.
- Streaming is a second event grammar over the same pipeline; an adapter
  would own mid-stream error frames it cannot derive from `[DONE]`.
- An adapter is a new untrusted wire format with no consumer named in the
  research, and every field would need strict allow-listing.
- If that changes, the only acceptable rollout is adapter-behind-flag over
  the existing `post_chat_completions` path (no new engine, no prompt-layout
  change), filed as exactly one thin-adapter ticket carrying this ticket's
  non-goals. None is filed now because the verdict is refuse.

## Change

- Decision spike: record accept / adapter-behind-flag / refuse for Anthropic-style `POST /v1/messages` against honkbox's existing native/OpenAI chat path. The decision must compare request shape, streaming event shape, tool-use/tool-result shape, and error shape (not just endpoint name).
- Ground in current code absence: no `/v1/messages` route and no Anthropic request/response DTO in `crates/server/src/salvo_routes/` or `crates/api-types/src/api/` (rg-confirmed; no `anthropic`/`messages` compat surface). Existing OpenAI-compat surfaces to map against: `POST /v1/chat/completions` (SSE, `OpenAiChatRequest`), `GET /v1/models`, `POST /v1/embeddings`, `POST /v1/images/generations|edits`, `POST /v1/audio/transcriptions|translations|speech`.
- If accepted, define the narrowest adapter boundary: translate Anthropic messages request/stream/tool-use/errors into the existing native/OpenAI chat execution path; no new inference engine, no prompt-layout/cache semantic changes, no provider-specific model naming. Name exactly one follow-up thin-adapter ticket only.
- If refused (or deferred), name the unsupported surface/error class and the client migration guidance (use OpenAI-compat `/v1/chat/completions` or native honkbox route).

## Acceptance criteria

- [x] Decision record states a verdict (accept / adapter-behind-flag / refuse) with rationale covering request, streaming, tool-use, and error-shape compatibility.
- [x] The record maps the minimum Anthropic `/v1/messages` surface to concrete honkbox OpenAI/native chat code paths and names gaps that would require semantic translation.
- [x] Code-grounding confirms absence of Anthropic `/v1/messages` route/DTO and lists the existing OpenAI-compat surfaces named above.
- [x] No route, DTO, capability, or runtime behavior changes lands in this ticket.
- [x] If accepted, exactly one follow-up thin-adapter ticket/slice is named with explicit non-goals (no broad Anthropic API mirror, no embeddings/images/audio/messages-batch parity claim).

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

## Outcome

Decision-only commit: this file and nothing else. No adapter, route, DTO or
flag lands; the verdict is refuse.

git issue: f97d335
