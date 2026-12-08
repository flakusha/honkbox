# TASK: Document the embeddings and rerank consumer pilot preconditions

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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

git issue: 54f95d0
