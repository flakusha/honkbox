# TASK: Persistent exact OCR result cache

Status: in progress
Priority: P1
Epic: epic-persistent-inference-cache
Owner: honkbox-cache-layout
Acceptance: a repeated OCR ingest hits the private persistent store after router/process restart, bypasses admission, creates a fresh job bundle with `cache_hit = true`, and misses on changed source/engine/version/language/DPI/mode or corrupt state.
Verification: `cargo test --locked -p honkbox-server --test persistent_cache`; `cargo test --locked -p honkbox-server --test ocr_ingest`; `bun run lint:rs`
Links: `TASK-persistent-cache-store.md`; `TASK-inference-cache-correctness.md`; `TASK-determinism-contract.md`; `.tmp/research/persistent-inference-cache-approach-2026-11-29.md` §7.1; `crates/server/src/routes/ocr_ingest.rs`; `crates/server/tests/ocr_ingest.rs`
Resources: per-test data dirs and deterministic in-process OCR pipeline; no GPU, model download, network, or shared global cache

## Change

- Replace the process-global OCR `RequestCache` with the private persistent
  store rooted in the request's `data_dir`.
- Extend the existing key with server-owned scope and Honkbox code version;
  retain source SHA-256, engine, model version, language, DPI, and mode.
- Resolve `data_dir` before lookup. A valid hit registers a fresh observable
  job but takes no residency lease; a miss keeps current admission behavior.
- Store only successful, non-cancelled canonical results with `cache_hit=false`;
  set `cache_hit=true` on the replay copy written to the fresh bundle.
- Treat store read/write failure as a miss/warn-only path; OCR execution and
  bundle publication continue.

## Acceptance criteria

- [ ] A new router using the same data dir replays the first result.
- [ ] Replay bypasses OCR admission and preserves pages/engine/mode.
- [ ] Every key-field change misses; different data dirs cannot cross-read.
- [ ] Corrupt cache state recomputes OCR rather than returning bad data.
- [ ] Cache failure never suppresses a completed job bundle.
- [ ] Existing 400/413/501/503 contracts remain unchanged.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

- Current OCR routes have no authenticated consumer id; v1 uses one explicit
  server-owned namespace and makes no cross-tenant claim.
- Source bytes are hashed before lookup; no path or raw payload enters a key.
- A disk hit still creates a fresh job id/bundle and never replays an artifact
  id as a new public result.
- Store quota/GC may evict entries; that is a miss, not a failed OCR job.

## Non-goals

No GPU lease changes, new public cache controls, cross-tenant reuse, model-backed
image response caching, or complete-response replay API.

git issue: 3f1863c