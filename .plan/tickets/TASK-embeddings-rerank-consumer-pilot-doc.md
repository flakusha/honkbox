# TASK: Document the embeddings and rerank consumer pilot preconditions

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-08)
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: one docs section lists every named preconditions code with anchors (`[V] crates/server/src/routes/embeddings.rs:47-68` / `[V] crates/server/src/routes/rerank.rs:24-63`): embeddings need `model` required and trimmed, unknown alias/slug returns 404 `model_not_found`, a known model without `capabilities.embeddings` returns 400 `not_embeddings_capable`, extra `input_type`/`provider` fields are ignored; rerank accepts TEI `texts[]` and Jina `documents[]`, `model` is optional, `features.rerank=true` is required or a named 501 answers, and the consumer points `RERANK_BASE_URL` at the honkbox `/v1` base while still needing a rerank model/role; native `/v1/transcribe` and `/v1/synthesize` are the wired paths while OpenAI-shaped audio and `/v1/systemone` need adapters/decisions, not config. `bun run docs:check` exits 0. No new config key, route, DTO, or model requirement.
Verification: `bun run docs:check`, `bun run plan:index:validate`, `bun run plan:index:check`
Links: `crates/server/src/routes/embeddings.rs:47-68`; `crates/server/src/routes/rerank.rs:24-63`; `.tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:79-83`; `TASK-audio-translations-route-contract.md`, `BUG-capabilities-rerank-flag-without-ranker.md`, `BUG-openapi-embeddings-unlisted.md` (server-side route/flag behavior, dedupe)
Sources: `.tmp/research/next-items-refresh-2026-12-08.md:27,60-69`
Resources: docs only; no model, GPU, port, DB, or network.

## Scope

- Document the embeddings pilot preconditions: `model` required and trimmed; unknown alias/slug → 404 `model_not_found`; known model without `capabilities.embeddings` → 400 `not_embeddings_capable`; extra `input_type`/`provider` fields are ignored **[V/D]**.
- Document rerank preconditions: TEI `texts[]` and Jina `documents[]` both accepted, `model` optional, `features.rerank=true` required or named 501; consumer points `RERANK_BASE_URL` at the honkbox `/v1` base and still needs a rerank model/role **[D]**.
- State the boundary: native `/v1/transcribe` + `/v1/synthesize` are already wired; OpenAI-shaped audio and `/v1/systemone` need adapters/decisions, not config.

## Acceptance criteria

- Section lists every named code above with `[V] embeddings.rs:47-68` / `[V] rerank.rs:24-63` anchors; `bun run docs:check` exits 0.
- No new config key, route, DTO, or model requirement; no claim that rerank works without a ranker seam.

## Dedupe

Route/flag tickets and `BUG-openapi-embeddings-unlisted.md` cover server behavior; this is the consumer-pilot precondition note.

## Outcome

Done 2026-12-08 (lane `feat/consumer-contracts-2026-12-08`). Added the
embeddings/rerank pilot-preconditions section to
`docs/guide/consumer-contracts.md`: embeddings `model` required and
trimmed (`[V] embeddings.rs:47`), unknown alias/slug 404
`model_not_found` (`[V] embeddings.rs:49-55`), known model without
`capabilities.embeddings` 400 `not_embeddings_capable`
(`[V] embeddings.rs:56-68`), extra `input_type`/`provider` ignored
(no `deny_unknown_fields` on `EmbeddingsRequest`); rerank TEI `texts[]`
and Jina `documents[]` both accepted with `texts` winning
(`[V] rerank.rs:24-63,76-88`), `model` optional (`[V] rerank.rs:57-59`),
`features.rerank=true` required or named 501
(`[V] rerank.rs:103-110`, flag at `runtime_config.rs:128-136`),
`RERANK_BASE_URL` at the honkbox `/v1` base with a rerank model/role
still needed, and no claim that rerank works without a ranker seam.
Boundary stated: native `/v1/transcribe` + `/v1/synthesize` wired;
OpenAI-shaped audio and `/v1/systemone` need adapters/decisions, not
config. No new config key, route, DTO, or model requirement. Gates:
`bun run docs:check` EXIT 0, `bun run plan:index:validate` EXIT 0.

git issue: 54f95d0

## Verification (2026-12-09)

Ran in this worktree: `bun run docs:check` EXIT 0 (18 files, links ok),
`bun run plan:index:validate` EXIT 0 (33 epics, 478 tickets),
`bun run plan:index:check` EXIT 0 (7 artifacts fresh). Every anchor in the
embeddings/rerank sections of `docs/guide/consumer-contracts.md` was
re-verified against this worktree's code on 2026-12-09; the stale
`features.rerank` framing was corrected: it is a `GET /v1/capabilities`
response field (`api-types/src/api/capabilities.rs:333-335`, predicate
`routes/capabilities.rs:466-468`), not a config key, with the sidecar
allowlist fallback at `rerank.rs:152-155`. No code change.

## Overlap

Commit 5feb3ff on branch codegen/drift-and-contract-guards-2026-12-09 implements this ticket in docs/guide/openai-compat.md and marks it done. This lane's copy (52084a66) covers the same embeddings/rerank preconditions in docs/guide/consumer-contracts.md. 5feb3ff carries the sharper code truth (features.rerank is a GET /v1/capabilities report field, not a config key; sidecar allowlist resolution at rerank.rs:152-155 when model is omitted), which this lane states more loosely via its runtime_config.rs:128-136 anchor; this lane adds the explicit 501 message text. Content overlap is near-total; this lane's distinct value is only the standalone page placement.
Overlap line (2026-12-09, verified against 5feb3ff and this worktree): exists only here — the explicit 501 message text and the RERANK_BASE_URL consumer instruction; exists only in 5feb3ff — the sidecar-truth chain ([python] enabled + model_allowlist switch, rerank.rs:152-155 allowlist fallback, capabilities.rs:466-468 predicate) and the trailing-slash /v1/rerank/ twin (rerank.rs:202-216), which this lane has now adopted into docs/guide/consumer-contracts.md.
