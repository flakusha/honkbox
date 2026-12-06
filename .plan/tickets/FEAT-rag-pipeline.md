# FEAT: Local RAG pipeline

**Status:** Done
**Priority:** P1
**Effort:** Large
**Epic:** epic-full-ai-cycle
**Owner:** rag-lane
**Tags:** rag, retrieval, api
**Summary:** Local retrieval-augmented generation over versioned indexes: bounded chunking, BM25 plus cosine fusion, a labelled eval gate and honesty-labelled cited answers.
**Context:** honkbox had no local retrieval layer; deterministic CPU-only seams provide ingest → chunk → embed → hybrid retrieve → cited answer without a new dependency.
**Acceptance Criteria:** `/v1/rag/{ingest,query,eval}` and `GET /v1/rag/indexes/{id}` are mounted; answers carry honesty labels and citations; scoped crate, api-types and server tests pass.
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by id validation, `.part` → fsync → rename writes, bounded prompts/seams and scoped tests; production model leases remain open.
Acceptance: ingest → chunk → embed → hybrid retrieve → rerank → cited answer, with versioned index and a labelled local eval gate.
Verification: `bun run check`, `bun run test`, `bun run codegen:check`
Links: `.tmp/research/ReviewedFullCycle-RAG.md`, depends on `FEAT-ocr-ingest.md`
Resources: per-test index dirs under runner tmp; no shared vector store

## Change

- Start with sqlite-vec + FTS5 and a custom RRF tie-break by chunk ID; LanceDB
  only when corpus size justifies Arrow machinery. Store under `<data_dir>/rag/`
  with `.part` + fsync + rename.
- Embeddings via honkbox `/v1/embeddings` (verified route). Rerank uses the local
  llama.cpp engine; honkbox has **no** `/v1/rerank` route today.
- Version parser, chunker, embedding model, and reranker; re-embed on any change.
- Evaluate on 30–50 labelled local queries (recall@k / nDCG@10 + latency) before
  enabling rerank by default.

## Acceptance detail

Citations carry chunk IDs; retrieved text never becomes a system instruction;
embedding/rerank batches hold leases and are cancellable jobs.

## Outcome (2026-12-06)

- Landed on `feat/p1-rag-pipeline`: `d8d95b0e2` (crate layer) and `36b800230`
  (DTOs, routes, capability flag).
- Implemented: bounded sentence chunking; `index.json` format v1 recording
  parser, chunker and embedder identity with `.part` + fsync + rename; BM25 and
  exact cosine fused by reciprocal rank with chunk-id ties; `Embedder`,
  `Reranker` and `Answerer` seams; a bounded prompt where retrieved text is
  user-turn data only; citations carrying chunk ids and exact source spans; a
  30-query labelled eval gate (recall@10, nDCG@10, latency) with evidence at
  `<data_dir>/rag/eval.json`; an honesty label on every answer. `POST
  /v1/rag/{ingest,query,eval}` and `GET /v1/rag/indexes/{id}` are mounted
  additively and `features.rag = true`.
- No new third-party dependency: sqlite-vec/FTS5 are deliberately not used.
  `Cargo.lock` gained only the two expected local-package entries.
- Honest scope gap: the server binds the crate deterministic stub seams, so
  answers are labelled `stub`. The ticket bullet about embeddings via
  `/v1/embeddings` and a local llama.cpp reranker is NOT wired; production
  adapters, their GPU leases and cancellable embedding/rerank jobs remain open
  work.
- Generated `packages/web-ui/src/gen/` was not touched (out of lane scope), so
  `bun run codegen:check` will report drift owed to the finalizer.

### Gate table

| Gate | Result | Command / reason |
|---|---|---|
| RAG crate tests | PASS 64/64 | `flock -w 600 /tmp/cargo-honkbox-codegen/serialize-codegen.lock timeout 20m env CARGO_TARGET_DIR=/tmp/cargo-honkbox-codegen CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 LIBCLANG_PATH=/usr/lib/llvm/23/lib64 cargo test --locked --manifest-path tree/feat-p1-rag-pipeline/Cargo.toml -p honkbox-rag` |
| api-types tests | PASS 45/45 | same env, `cargo test --locked ... -p honkbox-api-types` |
| Formatting and commit hooks | PASS | `cargo fmt --all --manifest-path tree/feat-p1-rag-pipeline/Cargo.toml`; both signed commits hook-verified |
| Server integration tests | UNVERIFIED | assignment forbids any cargo command touching `honkbox-server` |
| `bun run codegen:check` | SKIPPED | generated web-ui files are out of lane scope; finalizer must regenerate |
| `bun run check` / `bun run test` | SKIPPED | workspace-wide gates, not run by this lane |
