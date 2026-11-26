# TASK: Key the inline image response cache by checkpoint identity

Status: done
Priority: P0
Epic: epic-llm-expansion
Owner: honkbox-inference-identity (lane `feat/image-response-cache-identity`)
Acceptance: an inline image response is replayed from cache only while the startup checkpoint's bytes on disk match the identity the entry was rendered under; a same-path checkpoint replacement misses; an unverifiable checkpoint bypasses the cache with nothing inserted; a true hit still returns before GPU admission.
Verification: `TMPDIR="$PWD/.tmp" cargo test --locked -p honkbox-server --test image_cache_identity -- --test-threads=1`; `bun run test:server`; `bun run lint:rs`
Evidence (2026-11-29): `--no-default-features` image-cache identity suite 280 passed; bin `inference_identity` 12 passed; `cargo fmt --all -- --check` clean. `cargo clippy --all-targets -- -D warnings` stopped on pre-existing lints outside this lane (`crates/llm-worker/src/load_plan.rs:51`, plus untouched harnesses); no lane-file diagnostics. Full record: `.tmp/intercom/FIXED-image-response-cache-identity-2026-11-29.md`.
Links: `.plan/tickets/TASK-inference-cache-correctness.md` (parent: section 1, last bullet; acceptance detail 9); `.tmp/research/llm-runtime-memory-2026-11-25.md`; `crates/server/src/routes/images_generate.rs`; `crates/server/src/downloads.rs`; `crates/server/src/inference_identity.rs`
Resources: stub/counting `SdPipeline`, temp checkpoint files, in-process Salvo router; no GPU, no model download

## Premise (updated to master state, 2026-11-29)

The original premise is partly stale: master already carries an inline cache key with provenance — `routes/images_generate.rs` resolves the startup model to a catalog entry and mixes `downloads::artifact_sha256(entry.path)` (or the literal `"none"`) into the string key, ahead of LoRA resolution and `admit_then_register`. The residual gaps this ticket closes:

1. The `"none"` fallback still caches: an unverifiable checkpoint replayed old entries and inserted new ones under a slug-only key.
2. The digest came from the sidecar-only `artifact_sha256` (`None` for `Local`-origin sidecars) instead of the verified seam `downloads::verified_artifact_sha256` (rehashes on stamp mismatch, `ArtifactDigestError::ChangedDuringHash` on a mid-hash replacement).
3. The key component was a raw string, not a structured identity record.

## Change

- `inference_identity.rs`: `IdentityTask::Image` (record tag `"image"`); `TokenizerSource::External { sha256 }` is now live-constructed (the `#[allow(dead_code)]` dropped) — the `ash-sd` tokenizer component string is folded through SHA-256 so `External` always carries a well-formed digest. Unit tests in `inference_identity_tests.rs`.
- `routes/images_generate.rs`: `enum StartupCheckpointIdentity { Verified(InferenceIdentity), Stub, Unverifiable }` and the pure resolver `fn startup_checkpoint_identity(backend_id, tokenizer_digest, verified: Option<Result<String, ArtifactDigestError>>)`; `"stub"` backend → `Stub` (no file read: no digest is resolved for the stub backend even when the entry has a path), missing entry/path or any digest failure → `Unverifiable`, otherwise `Verified(InferenceIdentity::new(Image, [(Weights, digest)], External { .. }, options { backend_id }, engine_version_for(backend_id), CARGO_PKG_VERSION))`. `generation_cache_key` now takes the identity key (`identity.key()` or `"stub"`) in place of the raw sidecar digest. `Unverifiable` skips lookup AND insert (one `tracing::debug!`); a hit still returns before LoRA resolution and admission.
- `downloads.rs`: `pub struct StampDigestMemo`, keyed by `FileVersion` — the sidecar `FileStamp` (length + mtime) plus inode and ctime on Unix, the two facts a replacement cannot inherit (`cp -p`/`rsync -a`/`touch -r` carry length and mtime over to a copy; the copy still gets its own ctime). A warm request pays one metadata probe. The first verification of a path in the process may reuse a sidecar describing the file (the `verified_artifact_sha256` reuse rule, now `sidecar_or_hash`); every later change of version hashes in full (`hash_and_persist`) and never returns to the sidecar, which may still describe the previous bytes. Where std exposes no ctime (Windows) the version degrades to the stamp and its known limit stays. Unit tests: `memo_hashes_once_a_path_has_changed`, `memo_rejects_a_same_stamp_replacement` (Unix). Follow-up: `swap.rs`'s per-resolver memos should adopt this shared helper (sibling-owned file).

## Acceptance evidence

1. Same inline request twice replays: `tests/image_cache_identity.rs::same_inline_request_replays_without_rerendering` — render count 1, byte-equal replay.
2. Same-length replacement misses (`File::set_modified` makes the stamp change deterministic): `::same_length_replacement_misses_and_reinserts` — renders 1 → 2, new entry replays under the new identity. The same-stamp case (same length, same mtime, fresh inode via rename-over): `::same_stamp_replacement_misses` (Unix).
3. Unverifiable checkpoint renders fresh and inserts nothing: `::unverifiable_checkpoint_renders_fresh_and_inserts_nothing` (3 requests, 3 renders); pure resolver unit test `routes/images_generate.rs::resolver_maps_digest_outcomes` maps `ChangedDuringHash` and `Io` to `Unverifiable`.
4. Stub backend replays under `"stub"`: `::stub_backend_replays_under_the_stub_identity`.
Bypass invariant (hit before admission/LoRA/registration): unchanged request order in `post_images_generations` — lookup sits before `resolve_loras`/`admit_then_register`, covered by test 1 producing no job on the replay.

## Non-goals

- LoRA / ControlNet weight digests (their catalog paths ride the request and catalog components).
- Demand decomposition and byte-bearing admission (parent ticket, section 3).
- Adopting `StampDigestMemo` inside `swap.rs` (sibling-owned; follow-up).
- Windows: stable std exposes neither ctime nor a file index, so `FileVersion` degrades to the stamp there and an in-process same-stamp replacement is not detected.
- Revalidating the checkpoint before `cache.cache.put` (parent ticket, section 2): not done. An entry rendered while the checkpoint changed is filed under the pre-render identity; on Unix that identity cannot recur (ctime never repeats), so the entry is unreachable and expires with the 300 s TTL; on Windows the stamp-only limit applies.
