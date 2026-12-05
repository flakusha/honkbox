# TASK: decide `/v1/completions` legacy support

Status: proposed
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a dated decision record gives `/v1/completions` one explicit verdict — native route, attached-only, or named refusal — with client migration guidance mapping legacy text-completion fields onto honkbox's existing chat surfaces; no route, DTO, or runtime code lands in this ticket.
Verification: `bunx markdownlint-cli2 .plan/tickets/TASK-legacy-completions-support-decision.md`; `giwt plan check-links`; `rg -n '/v1/completions|text_completion' crates/ docs/` shows only the decision document, not an implementation.
Links: `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:64`; `.tmp/research/api-endpoints-inventory-2026-12-05.md:33-40,148-152`; `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:55`; `TASK-anthropic-messages-compat-decision.md` (same decision-record convention, different surface); `TASK-openai-compat-quirk-contracts.md` (non-goal:38).
Resources: doc-only; no route, no model/GPU/network, no new client fixture.

## Change

- Record the current absence: the mounted API branches are `crates/server/src/salvo_app.rs:22-45` over batches in `crates/server/src/salvo_routes/mod.rs:5-11`; there is no `/v1/completions` route and no text-completion DTO (rg over `crates/` finds no `text_completion`). Chat is served by `POST /v1/chat/completions` with required `model` (`crates/server/src/routes/openai_chat.rs:117-143`) and native `POST /v1/chat` (`crates/server/src/routes/chat.rs:70-85`).
- Pick exactly one verdict: (a) native legacy text-completion route, (b) attached-only — an attached OpenAI-compatible server owns the legacy path and honkbox does not proxy it, or (c) named refusal with an OpenAI-enveloped 404/400 that points clients to `/v1/chat/completions`. Default recommendation: (c) plus (b) guidance; (a) requires a separate implementation ticket with its own admission/job story.
- Add a migration table for clients: `prompt` becomes a single user message on `POST /v1/chat/completions` (where `model` is required); `max_tokens`/`temperature`/`seed` map to existing fields; `stop`, `suffix`, `echo`, and `logprobs` are explicitly unsupported with no silent approximation. Note that `/v1/transcribe` and `/v1/synthesize` are separate legacy honkbox surfaces, not part of this decision.
- If the verdict accepts a route or an adapter, name exactly one follow-up ticket/slice and stop; if it refuses, pin the status, envelope type, code, and message without inventing a new error code. Do not change `TASK-openai-compat-quirk-contracts.md` or the compat matrix in this ticket.

## Acceptance criteria

- [ ] The record is dated and states one verdict from the three options, grounded in the mounted-route/DTO absence above.
- [ ] The migration table covers `prompt`, `model`, `max_tokens`, `temperature`, `seed`, `stop`, `suffix`, `echo`, and `logprobs`, each marked supported, mapped, or unsupported.
- [ ] A refusal verdict pins status + envelope type + code + message; an acceptance verdict names exactly one follow-up ticket and adds no runtime code here.
- [ ] No route, DTO, OpenAPI, capability flag, or compat-matrix change lands in this ticket.
- [ ] The record does not broaden into a generic OpenAI/Anthropic shim or into native `/v1/chat` behavior.

## Caveats

- Legacy clients may send `/v1/completions` by default; a refusal must be discoverable in docs and in the named error message rather than a generic 404 from the router.
- Attached llama-server compatibility is a separate process; honkbox does not promise to relay raw legacy paths through the mesh or app proxy.
- A "no route today" claim is a code-grounded fact, not a permanent product decision; the decision is revisited by a later ticket if adoption changes.

## Non-goals

- No `/v1/completions` implementation, no text-completion DTO, no streaming text-completion frames.
- No Anthropic `/v1/messages` work (`TASK-anthropic-messages-compat-decision.md`).
- No change to the corrected OpenAI compat quirk ticket or its non-goals.
