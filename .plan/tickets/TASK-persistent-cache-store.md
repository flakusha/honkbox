# TASK: Private persistent cache store

Status: done (2026-11-29; exact-module tests pass; full server gate blocked by pre-existing compile errors)
Priority: P0
Epic: epic-persistent-inference-cache
Owner: honkbox-cache-layout
Acceptance: exact cache entries persist under `<data_dir>/cache/<namespace>/`, use hashed filenames and schema/key/payload checksums, honor TTL plus entry/byte quotas with oldest-first GC, publish atomically, and treat corrupt or orphaned state as a miss.
Verification: `cargo test --locked -p honkbox-server --test persistent_cache`; `cargo test --locked -p honkbox-server --test ocr_ingest`; `bun run lint:rs`
Links: `.tmp/research/persistent-inference-cache-approach-2026-11-29.md` §§3-5,9-10; `TASK-inference-cache-correctness.md`; `TASK-determinism-contract.md`; `crates/server/src/jobs.rs:507-515`; `crates/server/src/routes/ocr_ingest.rs`
Resources: unique gitignored `.tmp/` data dirs; no GPU, model download, network, database, or process-global mutable cache

## Change

- Add one private Rust module with a versioned JSON envelope containing schema,
  caller key, creation time, payload SHA-256, and payload.
- Hash namespace/key into filenames; never place prompts, paths, or raw keys in
  filenames or logs. Reject unsafe namespace names.
- Write a unique same-directory `.part`, fsync, then rename; metadata is the
  envelope's atomic commit point. Ignore orphan temporary files and remove stale
  parts best-effort.
- Verify schema, key, payload checksum, and TTL on read. Corruption, truncation,
  schema mismatch, and I/O errors are misses with bounded diagnostics.
- Enforce maximum entries and total bytes after commit; evict oldest created
  entries first with key tie-breaks. An entry larger than the byte budget is
  rejected without displacing valid entries.
- Keep the store caller-owned and per-data-dir; no global registry or second
  source of truth.

## Acceptance criteria

- [x] Same key round-trips across a new store instance; changed key misses.
- [x] Changed payload, schema, key, or truncation never returns data.
- [x] Crash/partial `.part` state is ignored and cannot become a hit.
- [x] Entry and byte quotas are enforced; oldest entries evict first.
- [x] Concurrent same-key writers leave one valid committed entry.
- [x] Namespace traversal and oversized entries are rejected.
- [x] No public artifact route or raw cache path is exposed.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

- Files can change between stat/read/rename; checksums and atomic commit prevent
  partial payloads from being served.
- Cache bytes remain private under the protected data dir and use owner-only
  permissions on Unix.
- Quota enforcement is best-effort under concurrent writers; losing a cache
  entry is acceptable, losing completed user output is not.
- v0 uses bounded filesystem scans, not SQLite. Add a derived index only after
  measured scan/restart cost requires it.

## Non-goals

No distributed tier, public cache API, model identity resolver, approximate
result reuse, or complete-response replay.

git issue: 09c35e0