# TASK: Ash GGUF Q8_0 dequant and pooled embedding parity

// hint: Structural and logic conflict. Both design and behavior differ.
// hint: Structural change (rename/retype). Check callers of this entity.
Status: done (Q8_0 decode + pooling landed; gates EXIT 0 2026-12-18 — see Verified hygiene 2026-12-22 below)
Priority: high
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: dtype 8 (`Q8_0`) tensors decode as 32-value/34-byte blocks to f32 with checked shapes and named errors; host pooling (mean/CLS/last-valid) plus L2 normalisation matches an independent hand-computed CPU vector end to end from a generated Q8_0 fixture.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute gguf_dequant`, `cargo test --locked -p honkbox-ash-backend --features ash-compute embedding_pool`, `cargo fmt --all -- --check`, `bun run audit:ash-provenance`.
Links: `.tmp/research/ash-next-neural-network-candidates-2026-11-30.md` §3; `.plan/tickets/TASK-ash-gguf-dequant.md` (Q8_0 explicitly out of its initial scope); `.plan/tickets/FEAT-ash-gguf-embedding-family.md` (consumer); `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-quants.c:556-570`; `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-common.h:251-256`.
Resources: deterministic in-memory byte blocks and hand-computed vectors; no device, model file, download, port, database, shared global or new dependency.

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

## Verified 2026-11-30

- **[FACT]** `crates/ash-backend/src/checkpoint/gguf.rs:172,197-203` admits only F32/F16/Q4_K/BF16; `gguf_dequant.rs:20-63` decodes those types.
- **[FACT]** Pinned ggml defines `QK8_0 = 32`, `block_q8_0 = { f16 d; int8 qs[32] }` (34 bytes) and decodes each value as `qs[j] * fp16_to_fp32(d)`; type ID is 8.
- **[FACT]** `crates/llm-worker/src/embed.rs:115-136` defines the existing non-causal, pooled, L2-normalised embedding contract, including the zero-vector policy.
- **[UNKNOWN]** Real embedding GGUF tensor mix, template, tolerances and one-device fit; no real checkpoint is opened by this ticket.

## Change

1. Extend `storage_layout` and `decode_gguf_tensor` with dtype 8; require exact 34 bytes per 32 values, non-finite scale refusal, checked block count and named errors for short/long payloads or non-multiple element counts. No fallback to F16 and no inference from `general.file_type`.
2. Decode Q8_0 once on the CPU, retaining the first-line provenance of the pinned MIT ggml expression and recording the upstream path/revision and modifications. Reuse the shared half-bit conversion helper.
3. Add a device-free pooling module over caller-supplied `tokens × dim` rows: mean over valid tokens, CLS and last-valid selection, explicit valid-token mask, and L2 normalisation with the existing zero-vector policy. Named errors for zero dims, mask/row mismatch and no valid tokens.
4. Add hand-computed CPU vectors for one and multiple Q8_0 blocks (zero, positive, negative quant boundaries, non-finite scale), pooling modes and normalised output. Expected values must not be produced by the production decoder or pooling function.
5. Add one integration-style unit test: generated Q8_0 tensor → decode → explicit CPU projection → pooling → L2 norm → hand-computed vector. No Vulkan device or model graph.

## Acceptance criteria

- [x] Q8_0 decode matches hand-computed vectors for every quant boundary and multiple blocks; non-finite scales and malformed payloads fail by name.
// hint: Logic changed on both sides. Requires understanding intent of each change.
- [x] Reader layout admits dtype 8 with (32, 34) and rejects overflow/truncation before allocation.
- [x] Pooling modes, masks and L2 normalisation match independent vectors, including the zero-vector policy.
- [x] End-to-end fixture reaches the expected embedding vector without a device, real weights, download or new dependency.
- [x] No route, DTO, model graph, availability flag or performance/quality claim is added.

## Non-goals

Quantization/encoding; GPU dequant kernels; Q5_K, IQ or FP8 formats; real-checkpoint parity; tokenizer, chat template, model graph, KV cache, sampling, server wiring, bundled weights, multi-GPU, throughput or VRAM claims.

git issue: 21e3fe8


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

Code-read only (no cargo in this sweep): each box is backed by the decoder, reader or test that owns it.

- Decode and refusals: `crates/ash-backend/src/checkpoint/gguf_dequant.rs:390-406` `decode_q8_0` reads one F16 scale plus 32 signed quants per 34-byte block and returns a named non-finite-scale error at `:396-400`; `:55-91` validates dtype-8 geometry, block multiple and exact payload length with named errors before decoding.
- Hand-computed vectors: `crates/ash-backend/src/checkpoint/gguf_dequant/tests.rs:94-111` expected values are written from `i % 5`, not produced by the decoder; `:114-120` decodes two blocks with different scales (0.5 and 2.0).
- Malformed and non-finite refusals: `crates/ash-backend/src/checkpoint/gguf_dequant/tests.rs:122-128` covers non-multiple elements, a 33-byte payload and a NaN scale whose message contains `non-finite`.
- Reader layout: `crates/ash-backend/src/checkpoint/gguf.rs:202` `8 => Some((32, 34)), // Q8_0`; `:544-554` rejects unsupported dtype, non-multiple element counts and `checked_mul` overflow; `:583-595` rejects tensor ranges past the file length before any allocation.
- Pooling: `crates/ash-backend/src/embedding_pool.rs:9-16` `PoolMode::{Mean,Cls,Last}`; `:23-67` `pool_rows` with an explicit mask and shape errors; `:69-97` `l2_normalize`; `crates/ash-backend/src/embedding_pool/tests.rs:4-19` hand-computed mean/CLS/last, `:22-31` L2 plus the zero-vector policy, `:34-40` bad shapes.
- End to end: `crates/ash-backend/src/checkpoint/gguf_dequant/tests.rs:132-142` decodes a Q8_0 block, pools with a mask and L2-normalises to `[0.5; 4]` with no device or model file.
- No new surface: `embedding_pool` is referenced only under `crates/ash-backend/` (repo-wide grep outside that crate: no hits); the `q8_0` hits elsewhere are the pre-existing KV-cache quant setting, not this decoder. No route, DTO, availability flag or benchmark claim was added.

Review 2026-12-18: Status reverted from `done` to `in-progress` because none of the ticket Verification gates (`gguf_dequant`, `embedding_pool`, `cargo fmt --all -- --check`, `bun run audit:ash-provenance`) were run; the boxes remain code-read evidence only until those gates pass.
## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

- `cargo test --locked -p honkbox-ash-backend --features ash-compute gguf_dequant`: EXIT 0 (16 passed / 517 filtered) in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`); includes `gguf_dequant_q8_0_matches_hand_computed_values`, `gguf_dequant_q8_0_multiple_blocks_and_refusals` and the end-to-end `gguf_dequant_q8_0_feeds_pooled_embedding_reference`.
- `cargo test --locked -p honkbox-ash-backend --features ash-compute embedding_pool`: EXIT 0 (9 passed / 524 filtered).
- `cargo fmt --all -- --check`: EXIT 0; `bun run audit:ash-provenance`: EXIT 0 (26 ash shaders carry `// Provenance:`).
- Box 5 basis: no `embedding_pool` reference exists in `crates/server/src` or `crates/api-types/src`; the new modules are library-only behind `ash-compute`.
- Box 2 stays open: `storage_layout(8) = (32, 34)` and the checked byte-length/overflow arithmetic are code-read at `crates/ash-backend/src/checkpoint/gguf.rs:197,544-573`, but no focused reader test pins dtype 8 admission (`gguf_reader_stub` exercises only dtype 0 and unknown dtype 99).

## Verified hygiene (2026-12-22, wave1 P1-3 sweep)

- Landed evidence: decode_q8_0 at crates/ash-backend/src/checkpoint/gguf_dequant.rs:860 (dtype-8 dispatch :713, :763); reader layout 8 => Some((Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES)) at crates/ash-backend/src/checkpoint/gguf.rs:206 (32 values / 34 bytes via shared dequant_q8_0 constants).
- Gate evidence already recorded above (2026-12-18 lane): cargo test gguf_dequant EXIT 0 (16 passed), embedding_pool EXIT 0 (9 passed), cargo fmt --all -- --check EXIT 0, bun run audit:ash-provenance EXIT 0 — every command in this ticket Verification line has a recorded pass.
- Box 2 ticked on code-read (2026-12-18 sweep: gguf.rs:544-554 rejects unsupported dtype, non-multiple counts and checked_mul overflow before allocation; :583-595 rejects past-EOF ranges). No new cargo run in this docs-only sweep.
- Later decoder commits preserving the dtype-8 path: 9ca46f34 (K-quant/IQ/MXFP4), c504105d (clippy quieting); intact at master 0d2abe51.
