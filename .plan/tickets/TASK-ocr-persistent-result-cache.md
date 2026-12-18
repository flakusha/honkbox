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

## Read-verified 2026-12-18 (no gates run)

Branch `fix/verify-grid-replay-2026-12-18`, by reading code only. Status stays `in progress`; no box ticked — every box needs the scoped test run (owed commands below). All six boxes have their code and named tests on the branch:

- Box 1 (new router replays first result): `crates/server/tests/ocr_ingest.rs:389` `cache_hit_survives_router_restart_and_data_dirs_are_isolated` (rebuilds the app, `replay.cache_hit` asserted at `:403`); store round-trip at `crates/server/tests/persistent_cache.rs:44` `round_trip_survives_new_store_and_namespaces_are_isolated`. Hit path: `crates/server/src/routes/ocr_ingest.rs:260-268`.
- Box 2 (bypasses admission, preserves pages/engine/mode): bypass code `ocr_ingest.rs:271-291` (hit registers a job with NO lease; miss takes `admission::acquire`), replay `cache_hit = true` at `:310`; test asserts pages+engine at `ocr_ingest.rs:404-405` (mode preserved by result clone; only the mode key-change is asserted at `:413-415`).
- Box 3 (every key-field change misses; data dirs isolated): key builder `ocr_ingest.rs:230-246` covers sha256/engine/model_version/language/dpi/mode + `CARGO_PKG_VERSION` (`:246`); data-dir isolation asserted at `ocr_ingest.rs:407-410`, mode-change miss at `:413-415`. Per-field misses for engine/language/dpi are proven only by key construction, not named tests.
- Box 4 (corrupt cache recomputes): `crates/server/tests/ocr_ingest.rs:419` `corrupt_persistent_cache_recomputes_instead_of_replaying`; `crates/server/tests/persistent_cache.rs:61` `corrupt_truncated_and_tampered_entries_are_misses`; warn-only read path `ocr_ingest.rs:264-267`.
- Box 5 (cache failure never suppresses a completed bundle): warn-only write path `ocr_ingest.rs:328-331` (put failure logs and continues to `commit` at `:339`). No named test exercises the write-failure path — covered by code reading only.
- Box 6 (400/413/501/503 unchanged): `crates/server/tests/ocr_ingest.rs:458` `missing_weights_is_named_501_and_matches_capabilities`, `:476` `pdf_raster_modes_are_named_501`, `:489` `path_free_and_bounded_inputs_are_named_errors` (400/413), `:529` `absent_data_dir_is_named_503`.
- Owed gates: `cargo test --locked -p honkbox-server --test ocr_ingest --test persistent_cache`, then `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` (ticket Verification also lists `bun run lint:rs`).