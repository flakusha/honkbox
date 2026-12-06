# TASK: decide `/v1/completions` legacy support

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-06; decision section in this file)
Priority: P2
Epic: epic-capabilities-contract
Owner: compat-decisions-lane
Acceptance: a dated decision record gives `/v1/completions` one explicit verdict — native route, attached-only, or named refusal — with client migration guidance mapping legacy text-completion fields onto honkbox's existing chat surfaces; no route, DTO, or runtime code lands in this ticket.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-legacy-completions-support-decision.md`; `giwt plan check-links`; `rg -n '/v1/completions|text_completion' crates/ docs/` shows only the decision document, not an implementation.
Links: `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:64`; `.tmp/research/api-endpoints-inventory-2026-12-05.md:33-40,148-152`; `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:55`; `TASK-anthropic-messages-compat-decision.md` (same decision-record convention, different surface); `TASK-openai-compat-quirk-contracts.md` (non-goal:38).
Resources: doc-only; no route, no model/GPU/network, no new client fixture.

## Decision (2026-12-06)

Verdict: **(c) named refusal**, with (b) as operator guidance. honkbox serves
no `/v1/completions` and no text-completion DTO; clients move to
`POST /v1/chat/completions`. An operator who needs the legacy path runs an
attached OpenAI-compatible server that owns it; honkbox does not proxy it.

### Evidence (master `4de2bc53`, read, not executed)

- No `/v1/completions` route and no `text_completion` type under `crates/`:
  `rg -n '/v1/completions|text_completion' crates/` -> no matches.
- The API router mounts seven batches only
  (`crates/server/src/salvo_app.rs:22-30`); the chat batch registers
  `v1/chat/completions` and the audio routes
  (`crates/server/src/salvo_routes/specials.rs:344-348`).
- Today the path answers the router's bare 404 with an empty body: `/v1` is
  an API root, so `is_ui_path` keeps it off the UI fallback
  (`crates/server/src/salvo_app.rs:13-19`). [INFERENCE from code: not sent on
  the wire in this lane.]
- `/v1/chat/completions` needs `model`: omitted or empty is a 400
  `model_required`, unknown is a 404 `model_not_found`
  (`crates/server/src/routes/openai_chat.rs:150-168`).
- Native `/v1/chat` keeps a different contract (empty `model` = startup
  model, `crates/server/src/routes/ui.rs:28-42`; plain-text errors,
  `crates/server/src/routes/chat.rs:76-82`), so it is not the migration
  target.

Why not (a) native route: a raw-prompt completion needs its own admission
and job story plus a new DTO, OpenAPI rows and capability flag, and no
consumer is named; `TASK-openai-compat-quirk-contracts.md` lists the legacy
surface as a non-goal. Why not (b) alone: an operator cannot point a legacy
client at honkbox and learn why it fails; the refusal has to be named.

### Refusal contract (to implement elsewhere; no runtime code lands here)

| Field | Value |
| --- | --- |
| status | 404 |
| body | `OpenAiError` (`crates/api-types/src/api/chat_openai.rs`, `OpenAiError::new`) |
| `error.type` | `invalid_request_error` (404 arm of the status derivation) |
| `error.code` | none: the handler returns `None` and the wire shows `"code": null`; no existing code names a missing route and none is invented |
| `error.message` | `legacy text completions are not served: send the prompt as a single user message to POST /v1/chat/completions` |

Rendering it is a one-handler change on a new route and is left to a
separate implementation ticket; none is filed from this decision-only record.

### Migration table (legacy field -> `POST /v1/chat/completions`)

| Legacy field | Status | On honkbox |
| --- | --- | --- |
| `prompt` | mapped | one `{"role":"user","content":<prompt>}` entry in `messages` |
| `model` | mapped | required: an operator alias or registry slug from `GET /v1/models` |
| `max_tokens` | supported | same name (`crates/api-types/src/api/chat_openai.rs`, `OpenAiChatRequest::max_tokens`) |
| `temperature` | supported | same name |
| `seed` | supported | same name, honored end to end |
| `stop` | unsupported | not a field; unknown keys are silently ignored today, so sending it changes nothing |
| `suffix` | unsupported | same |
| `echo` | unsupported | same |
| `logprobs` | unsupported | same |

`/v1/transcribe` and `/v1/synthesize` are honkbox's own native audio surfaces
and are outside this decision.

## Change

- Record the current absence: the mounted API branches are `crates/server/src/salvo_app.rs:22-45` over batches in `crates/server/src/salvo_routes/mod.rs:5-11`; there is no `/v1/completions` route and no text-completion DTO (rg over `crates/` finds no `text_completion`). Chat is served by `POST /v1/chat/completions` with required `model` (`crates/server/src/routes/openai_chat.rs:117-143`) and native `POST /v1/chat` (`crates/server/src/routes/chat.rs:70-85`).
- Pick exactly one verdict: (a) native legacy text-completion route, (b) attached-only — an attached OpenAI-compatible server owns the legacy path and honkbox does not proxy it, or (c) named refusal with an OpenAI-enveloped 404/400 that points clients to `/v1/chat/completions`. Default recommendation: (c) plus (b) guidance; (a) requires a separate implementation ticket with its own admission/job story.
- Add a migration table for clients: `prompt` becomes a single user message on `POST /v1/chat/completions` (where `model` is required); `max_tokens`/`temperature`/`seed` map to existing fields; `stop`, `suffix`, `echo`, and `logprobs` are explicitly unsupported with no silent approximation. Note that `/v1/transcribe` and `/v1/synthesize` are separate legacy honkbox surfaces, not part of this decision.
- If the verdict accepts a route or an adapter, name exactly one follow-up ticket/slice and stop; if it refuses, pin the status, envelope type, code, and message without inventing a new error code. Do not change `TASK-openai-compat-quirk-contracts.md` or the compat matrix in this ticket.

## Acceptance criteria

- [x] The record is dated and states one verdict from the three options, grounded in the mounted-route/DTO absence above.
- [x] The migration table covers `prompt`, `model`, `max_tokens`, `temperature`, `seed`, `stop`, `suffix`, `echo`, and `logprobs`, each marked supported, mapped, or unsupported.
- [x] A refusal verdict pins status + envelope type + code + message; an acceptance verdict names exactly one follow-up ticket and adds no runtime code here.
- [x] No route, DTO, OpenAPI, capability flag, or compat-matrix change lands in this ticket.
- [x] The record does not broaden into a generic OpenAI/Anthropic shim or into native `/v1/chat` behavior.

## Caveats

- Legacy clients may send `/v1/completions` by default; a refusal must be discoverable in docs and in the named error message rather than a generic 404 from the router.
- Attached llama-server compatibility is a separate process; honkbox does not promise to relay raw legacy paths through the mesh or app proxy.
- A "no route today" claim is a code-grounded fact, not a permanent product decision; the decision is revisited by a later ticket if adoption changes.

## Non-goals

- No `/v1/completions` implementation, no text-completion DTO, no streaming text-completion frames.
- No Anthropic `/v1/messages` work (`TASK-anthropic-messages-compat-decision.md`).
- No change to the corrected OpenAI compat quirk ticket or its non-goals.

## Outcome

Decision-only commit: this file and nothing else. The refusal route described
above is not implemented; the bare router 404 is what clients meet today.
