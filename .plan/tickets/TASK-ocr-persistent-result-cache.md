# TASK: Persistent exact OCR result cache

Status: done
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

- [x] A new router using the same data dir replays the first result.
- [x] Replay bypasses OCR admission and preserves pages/engine/mode.
- [x] Every key-field change misses; different data dirs cannot cross-read.
- [x] Corrupt cache state recomputes OCR rather than returning bad data.
- [x] Cache failure never suppresses a completed job bundle.
- [x] Existing 400/413/501/503 contracts remain unchanged.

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

Status stays `in progress` and every ticked acceptance box above is **UNVERIFIED**: no cargo/bun gate has executed against this code, so execution proof is still owed (commands at the end of this section). Boxes are ticked on code-reading plus the presence of the named test only. [SUPERSEDED 2026-12-18: reviewer ran the behavior gates green; see the Verified block below. `bun run lint:rs` remains unrun.]

- Box 1 (new router replays first result): `crates/server/tests/ocr_ingest.rs:389` `cache_hit_survives_router_restart_and_data_dirs_are_isolated` (rebuilds the app, `replay.cache_hit` asserted at `:403`); store round-trip at `crates/server/tests/persistent_cache.rs:44` `round_trip_survives_new_store_and_namespaces_are_isolated`. Hit path: `crates/server/src/routes/ocr_ingest.rs:260-268`.
- Box 2 (bypasses admission, preserves pages/engine/mode): bypass code `ocr_ingest.rs:271-291` (hit registers a job with NO lease; miss takes `admission::acquire`), replay `cache_hit = true` at `:310`; test asserts pages+engine at `ocr_ingest.rs:404-405` (mode preserved by result clone; only the mode key-change is asserted at `:413-415`).
- Box 3 (every key-field change misses; data dirs isolated): key builder `ocr_ingest.rs:230-246` covers sha256/engine/model_version/language/dpi/mode + `CARGO_PKG_VERSION` (`:246`); data-dir isolation asserted at `ocr_ingest.rs:407-410`, mode-change miss at `:413-415`. Per-field misses for engine/language/dpi are proven only by key construction, not named tests.
- Box 4 (corrupt cache recomputes): `crates/server/tests/ocr_ingest.rs:419` `corrupt_persistent_cache_recomputes_instead_of_replaying`; `crates/server/tests/persistent_cache.rs:61` `corrupt_truncated_and_tampered_entries_are_misses`; warn-only read path `ocr_ingest.rs:264-267`.
- Box 5 (cache failure never suppresses a completed bundle): warn-only write path `ocr_ingest.rs:328-332` (put failure logs and continues to `commit` at `:339`); named test `crates/server/tests/ocr_ingest.rs:447-466` `cache_write_failure_still_publishes_completed_job_bundle` pre-creates `data_dir/cache/<OCR_CACHE_NAMESPACE>` as a regular file, asserts 202, a published result bundle, and `cache_hit == false` (written, not executed).
- Box 6 (400/413/501/503 unchanged): `crates/server/tests/ocr_ingest.rs:480` `missing_weights_is_named_501_and_matches_capabilities` (`#[tokio::test]` at `:479`), `:498` `pdf_raster_modes_are_named_501` (`:497`), `:511` `path_free_and_bounded_inputs_are_named_errors` (400/413, `:510`), `:551` `absent_data_dir_is_named_503` (`:550`).
- Owed gates: `cargo test --locked -p honkbox-server --test ocr_ingest --test persistent_cache`; `cargo fmt --all -- --check`; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` (ticket Verification also lists `bun run lint:rs`).

## Outcome 2026-12-18 (wave4, no gates run)

Branch `lane/wave4-2026-12-18`; code-reading only, nothing compiled, the new test is WRITTEN BUT NOT EXECUTED. Status stays `in progress`; all ticks are unverified until the gates below pass. [SUPERSEDED 2026-12-18: reviewer ran `ocr_ingest` + `persistent_cache` green, including the new test; see Verified block below. `bun run lint:rs` remains unrun.]

- Box 5: added `cache_write_failure_still_publishes_completed_job_bundle` at `crates/server/tests/ocr_ingest.rs:447-466`. It pre-creates `data_dir/cache/<OCR_CACHE_NAMESPACE>` (`OCR_CACHE_NAMESPACE` = `ocr-server-v2`, `crates/server/src/routes/ocr_ingest.rs:65`) as a regular file before the first OCR request; `try_new` (`crates/server/src/cache.rs:37-61`) only constructs the path, `get` (`:64-101`) errors warn-only (`ocr_ingest.rs:260-267`), `put` -> `write_atomic` `create_dir_all` (`cache.rs:103-119`, `:210-214`) fails warn-only (`ocr_ingest.rs:325-332`), and `commit` still runs (`:339`). The test asserts HTTP 202, a normal result bundle, `page_count == 1`, `mode == LayoutRegions`, `cache_hit == false`, and that the blocking file survived.
- Owed gates: `cargo test --locked -p honkbox-server --test ocr_ingest --test persistent_cache`; `cargo fmt --all -- --check`; scoped clippy `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` (ticket Verification also lists `bun run lint:rs`).

## Verified 2026-12-18 (reviewer gates, branch `lane/wave4-2026-12-18`)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18`; `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, flock-serialized on `/tmp/honkbox-cargo.lock`; `bun scripts/vendor-patches.ts sync` EXIT 0 first.

- `cargo fmt --all -- --check` EXIT 0 (clean).
- `cargo test --locked -p honkbox-server --test ocr_ingest --test persistent_cache` EXIT 0: `ocr_ingest` 691 passed; 0 failed; 1 ignored; `persistent_cache` 7 passed; 0 failed. Both suites passed, including `cache_write_failure_still_publishes_completed_job_bundle`.
- Remaining unrun gate: `bun run lint:rs` (workspace clippy; excluded from this wave). Status stays `in progress` until it runs. [SUPERSEDED 2026-12-19: `bun run lint:rs` EXIT 0 recorded on exact tip in `FIXED-wave4-land-2026-12-18.md:34`; status now `done`, see Gate close-out 2026-12-19.]

## Gate close-out 2026-12-19 (recorded evidence only; no gates run this turn)

Status: done — all six acceptance boxes are ticked and every ticket Verification gate is recorded green.

- `bun run lint:rs` EXIT 0 — `FIXED-wave4-land-2026-12-18.md:34` (gates on exact tip `e9791bf3`, the commit carrying this ticket's new test; finalized to master as `2955a046`). `cargo fmt --all -- --check` EXIT 0 at `:32`; `cargo clippy -p honkbox-server --all-targets -D warnings` EXIT 0 at `:33`.
- `cargo test -p honkbox-server --test ocr_ingest --test persistent_cache` EXIT 0 — `FIXED-wave4-land-2026-12-18.md:29` (header `:28` states `--locked`); reviewer run `FIXED-wave4-2026-12-18.md` gate b and `.tmp/intercom/gate-wave4-b.log:875-902` (`cache_write_failure_still_publishes_completed_job_bundle ... ok` at `:876`, `ocr_ingest` 691 passed at `:889`, `persistent_cache` 7 passed at `:902`).
- `bun run codegen:check` EXIT 0 post-land on master `12486d7e` — `FIXED-bughunt-finalize-2026-12-18.md:49` (extra workspace gate; ticket Verification does not require it and this slice changed no DTO/OpenAPI surface).
- Implementation re-verified on current master `12486d7e`: `crates/server/src/routes/ocr_ingest.rs:65,230-246,260-268,271-291,310,328-332,339,354-368`; `crates/server/src/cache.rs:37-122`; tests `crates/server/tests/ocr_ingest.rs:389,419,448,480,498,511,551` and `crates/server/tests/persistent_cache.rs:44,61`.

## Owed gates (2026-12-19)

- None remaining for this ticket: ticket Verification `cargo test --locked -p honkbox-server --test persistent_cache`, `cargo test --locked -p honkbox-server --test ocr_ingest`, and `bun run lint:rs` are all covered by the recorded green runs cited above.