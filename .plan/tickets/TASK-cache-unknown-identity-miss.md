# TASK: Fail closed to a miss on unknown inline-image cache identity

Status: implemented (verification bounded; see Verification)
Priority: P0
Epic: epic-llm-expansion
Owner: n1-cacheid-good (lane N1 / D3)
Acceptance: an inline generation response is replayed only when the checkpoint digest, all required tokenizer assets, and every LoRA adapter digest are known. A missing or changed required identity misses on lookup AND insert; no `"none"` sentinel is cacheable. Fully identified requests still replay byte-for-byte, and unrelated catalog discoveries do not invalidate entries. Public request shapes, `AppConfig`, and dependencies are unchanged.
Verification:
- `rustfmt --check --edition 2024 crates/server/src/request_cache.rs crates/server/src/routes/images_generate.rs crates/server/tests/cache_unknown_identity.rs` — clean (after one formatting pass on `images_generate.rs`).
- `CARGO_TARGET_DIR=/tmp/cargo-stub cargo test --locked -p honkbox-server --test cache_unknown_identity -- --test-threads=1` — killed at the 300 s bound while compiling cold vendored dependencies (`aws-lc-rs`, `diffusion-rs-sys`, `whisper-rs-sys`, …); no test results or compiler diagnostics were produced. `CARGO_TARGET_DIR=/tmp/cargo-stub cargo check --locked --no-default-features -p honkbox-server --test cache_unknown_identity` likewise hit the 280 s inner bound mid-dependency-check. LSP CLI is unavailable in this workspace; static checks used `rustfmt --check` (parse), `ast_grep` presence checks, and source review. Full record: `.tmp/intercom/LANE-N1-cache-miss-2026-11-30.md`.
Links: `.tmp/research/persistent-inference-cache-approach-2026-11-29.md` (section 2, "Blocking existing defect"), `.plan/tickets/TASK-image-response-cache-identity.md`, `crates/recognition-worker/src/lib.rs` (OCR key precedent).
Resources: bounded fake deps only — counting `SdPipeline`, temp checkpoint/adapter/tokenizer files, in-process Salvo router; no GPU and no model downloads.

## B6 closeout observation (2026-12-14)

`cargo test --locked -p honkbox-server --test cache_unknown_identity` on master `e4a256ab` (fin dir, fresh worktree): 482 passed / 1 failed / 1 ignored, reproduced identically in the full `test:server` run and scoped rerun. Failure: `lora_digest_changes_and_missing_adapter_bypass` panics at tests/cache_unknown_identity.rs:355 — first LoRA generate returns 501, expected 200. Deterministic on current master; this is the sole blocker for the B6 G1/G2 ticket flips. Logs: `.tmp/b6-row1-testserver.log`, `.tmp/b6-scoped.log` (branch docs/b6-closeout-2026-12-14 worktree).
Resolved for the B6 gate (2026-12-17): the `cache_unknown_identity` binary is green in a full `bun run test:server` EXIT 0 run (every test binary 0 failed); log `.tmp/b6-test-server-2026-12-17k.log`. The `lora_digest_changes_and_missing_adapter_bypass` failure no longer reproduces.

## Change

- `request_cache.rs`: `CacheKey::{Identified, Unknown}` plus `get_identified`/`put_identified` — one shared fail-closed seam, so an unknown identity cannot hit or insert.
- `images_generate.rs`: `ash_tokenizer_digest` returns `Option<String>` (no `"none"` marker); the identity resolver requires real tokenizer content for `ash-sd` and uses `Embedded` for backends whose tokenizer is in the weights; verified LoRA adapter digests join the key; the whole-catalog hash is replaced by the resolved model entry's canonical hash; LoRA resolution/verification moved before lookup; lookup and insert route through the fail-closed seam.
- `tests/cache_unknown_identity.rs`: route-level deterministic tests for missing model digest, missing tokenizer digest (and recovered identified replay), changed LoRA digest, missing LoRA digest, and unchanged fully identified replay.

## Non-goals

- Persistent cache store, ControlNet image digests, and `swap.rs` adoption of `StampDigestMemo` (other tickets).
- Vendoring/repairing missing build dependencies or running the full workspace suite (outside this lane's bound).

## 2026-12-14 root cause + fix

- Root cause (test fixture, not product regression): `StubPipeline::generate` now correctly refuses LoRA conditioning with `SdError::UnsupportedConditioning { field: \"loras\" }` (`crates/sd-core/src/lib.rs`, intentional safety guard — stub cannot apply LoRAs). The test's `CountingSd` double (backend_id `count-sd`, non-stub so verified checkpoint digest path is exercised) delegated to `StubPipeline`, so the route pre-flight (which only blocks `ash-sd`) passed but the pipeline returned `conditioning_unsupported` → 501. The cache/LoRA-digest logic was not at fault.
- Fix: `CountingSd` renders via `StubPipeline` with `loras` stripped from the cloned request (route has already resolved/digested LoRAs for cache identity before pipeline call). This keeps the double's meaning (\"a backend that applies LoRAs\") honest without weakening the StubPipeline guard.
- Verification (tree/fix-cache-lora-501-2026-12-14, off master d7f6c9ee, fin dir /tmp/cargo-honkbox-fin, CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin LIBCLANG_PATH=/usr/lib/llvm/23/lib64): repro before fix = FAIL `lora_digest_changes_and_missing_adapter_bypass` (501 != 200 at crates/server/tests/cache_unknown_identity.rs:355); after fix `--test cache_unknown_identity lora_digest_changes_and_missing_adapter_bypass -- --nocapture` PASS (1 passed, 485 filtered, 0.17s) ×2; full `--test cache_unknown_identity` PASS (486 passed, 1 ignored, 0 failed, 2 suites, 2.16s); `cargo fmt -p honkbox-server -- --check` clean; `cargo clippy --locked -p honkbox-server --test cache_unknown_identity -- -D warnings` 0 errors (bindgen-generated warnings only).
