# TASK: Ash Q4_K_XL 176-byte block decode primitive

Status: done (176-byte Q5_K-block decode landed and wired; gates EXIT 0 — see Verified hygiene 2026-12-22 below)
Priority: high
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: A disconnected CPU primitive decodes the 256-value / 176-byte K-quant block used by UD-Q4_K_XL GGUFs to flat f32 with exact-length validation, finite super-scale/min refusal and named `VkError::Device` errors; a hand-computed tiny block fixture matches an independent unpack reference; repeated calls are bit-stable. No module wiring, dtype registration, DTO, route, dependency or generated-file change.
Verification: `rustfmt --edition 2024 --check crates/ash-backend/src/q4k_xl_stub.rs`; `rustc --edition 2024 --test .tmp/q4k_xl_stub_harness_2026-11-30.rs -o /tmp/q4k_xl_stub_test && /tmp/q4k_xl_stub_test` (isolated harness; no workspace build). Both commands complete well under 120 s.
Links: `.tmp/research/ash-network-support-coverage-2026-11-30.md:134`; `.tmp/research/ash-inkling2-implementation-candidate-2026-11-25.md:104`; `crates/ash-backend/src/checkpoint/gguf_dequant.rs:144-185` (landed Q4_K and `scale_min`); `crates/ash-backend/src/dequant_q8_0.rs:14-37` (named `VkError` convention); `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-common.h:340-356`; `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-quants.c:1741-1766`.
Resources: in-memory 176-byte fixture and hand-computed f32 vector; no device, model file, download, port, database, shared global or new dependency.

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

## Verified 2026-11-30

- **[FACT]** `.tmp/research/ash-network-support-coverage-2026-11-30.md:134` lists Q4_K_XL decode as a shared primitive gap: Inkling-2 GGUF consumer, Q4_K only on master, smallest proof "tiny block vs upstream CPU unpack, non-finite scale refusal".
- **[FACT]** `crates/ash-backend/src/checkpoint/gguf_dequant.rs:16-17,144-185` decodes dtype 12 (Q4_K) at 256 values / 144 bytes and reuses a 6-bit `scale_min` pack; there is no 176-byte path and no dtype 13 path on master.
- **[FACT]** Pinned ggml `block_q5_K` is 2 + 2 half words, 12 packed 6-bit scale/min bytes, 128 low 4-bit quants and 32 high bits = 176 bytes for 256 values; `dequantize_row_q5_K` reconstructs `d * scale * (ql + 16*qh) - dmin * min` per 32-value lane (`ggml-common.h:340-356`, `ggml-quants.c:1741-1766`).
- **[FACT]** Public descriptions of `UD-Q4_K_XL` name a mixed-quant GGUF (Q4_K / Q5_K / Q6_K / Q8_0 / IQ types), not a distinct dtype; type id 13 is ggml `Q5_K`, the 176-byte block that carries the extra FFN gate/up bits. This ticket claims only that block decode, not file-level quant dispatch.
- **[UNKNOWN]** Inkling-2 tensor mix, tolerance, device fit and real-checkpoint parity; no model bytes are opened here.

## Change

1. Add a disconnected `crates/ash-backend/src/q4k_xl_stub.rs` with the 256/176 geometry, dtype id 13, `validate` and `decode`, reusing the landed `scale_min`, the crate's half-bit conversion and the sibling `VkError::Device` naming convention.
2. Refuse zero/non-multiple element counts, any payload whose length is not exactly 176 bytes per block, overflow, allocation failure and non-finite `d`/`dmin` with distinct named messages per block index.
3. Decode deterministically to f32 in GGUF storage order; no fallback, no inference from `general.file_type`, no quantization path.
4. Add in-file tests: hand-computed one-block fixture against an independent byte-offset unpack, infinite-scale and NaN-min refusal, short/long/non-multiple payload refusal, and repeated-call stability over two blocks.
5. Leave module registration, reader admission, tensor dispatch, GPU kernel, shader and dependency work to a later consumer ticket.

## Acceptance criteria

- [x] One 176-byte block decodes to 256 finite f32 values matching the independent hand-computed vector exactly.
- [x] Non-finite super scales/mins and wrong-length payloads fail with named errors before allocation.
- [x] Repeated decode calls on the same bytes produce identical vectors; multi-block payloads decode in storage order.
- [x] Only the new source file, this ticket and the lane outcome change; no workspace build, git state command or commit. (Original disconnected-lane constraint; superseded by the wiring recorded below — module registered in crates/ash-backend/src/lib.rs:314 and committed 5663631a.)

## Non-goals

Quantization/encoding, mixed-quant file parsing, GGUF reader admission, dtype registration, shader or Vulkan kernel, real-checkpoint parity, Inkling-2 model graph, tokenizer, KV cache, sampling, server wiring, bundled weights, throughput or VRAM claims.

## Wiring note

`VkError` and `checkpoint::half_bits_to_f32` are crate items gated by / defined in `crates/ash-backend/src/lib.rs:122-124` and `checkpoint.rs:119-142`. A future wiring ticket must add the module behind the same `ash-compute` feature gate as its consumer and run the crate's normal gates; this lane deliberately does not touch `lib.rs`, `Cargo.toml` or generated indexes.

## Ported (2026-12-09)

Ported the `qh`-before-`qs` read-order fix from `feat/p2-ash-family-proofs`
commit `1f7ef58d` onto branch `port/ash-q4k-tokenizer-hygiene-2026-12-09`
(worktree tree/port-ash-q4k-tokenizer-hygiene-2026-12-09, cut from master
`6ee83498`): commit `5663631`. Negative control (fix reverted):
`q4k_xl_block_matches_hand_computed_unpack` FAILED, value 0 got 38.5 want
-1.5; restored: `cargo test --locked -p honkbox-ash-backend --features
ash-compute q4k` EXIT 0, 8 passed / 0 failed. Full gates EXIT 0:
ash-compute/ash-sd/ash-llm crate tests (375 passed / 0 failed on ash-llm),
clippy clean apart from the pre-existing `device.rs:273` /
`pipeline_cache.rs:171` clippy-1.100 findings, `cargo fmt --all --check` 0,
`docs:check` 0.


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

Code-read only (no cargo in this sweep).

- Geometry: `crates/ash-backend/src/q4k_xl_stub.rs:19-24` dtype 13, 256 values and 176 bytes per block.
- Validation before allocation: `crates/ash-backend/src/q4k_xl_stub.rs:31-62` refuses zero/non-multiple counts (`:32-36`), `checked_mul` overflow (`:38-40`), any length other than exactly 176 bytes per block (`:41-46`), and non-finite `d`/`dmin` with distinct per-block named messages (`:47-60`); `:65-69` reserves only after `validate`.
- Hand-computed block: `crates/ash-backend/src/q4k_xl_stub/tests.rs:22-91` builds the block by field offsets, unpacks the reference independently (`:26-38`) and pins hand-computed spot values (`:69-90`), including `qh`-before-`qs` order.
- Refusals: `crates/ash-backend/src/q4k_xl_stub/tests.rs:93-106` infinite scale and NaN min as `VkError::Device`; `:108-119` short, long and non-multiple payloads.
- Stability and storage order: `crates/ash-backend/src/q4k_xl_stub/tests.rs:121-132` two blocks decode twice identically and the first block matches the single-block decode.

Remaining gap: box 4 is a lane-process claim that a code read cannot verify, and the tree now also registers the module at `crates/ash-backend/src/lib.rs:314`; the ticket's own `## Ported (2026-12-09)` section records commit `5663631`. Left unticked rather than assumed.
## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

- `cargo test --locked -p honkbox-ash-backend --features ash-compute q4k_xl`: EXIT 0 (4 passed / 529 filtered) in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`).
- `rustfmt --edition 2024 --check crates/ash-backend/src/q4k_xl_stub.rs`: EXIT 0.
- Box 4 stays open: it describes the original disconnected-lane scope, but the module is now registered at `crates/ash-backend/src/lib.rs:314` behind `#[cfg(feature = "ash-compute")]` with tests in `q4k_xl_stub/tests.rs`, and this verification itself ran a workspace cargo command.

## Verified hygiene (2026-12-22, wave1 P1-3 sweep)

- Landed evidence: crates/ash-backend/src/q4k_xl_stub.rs on master (dtype 13, 256 values, 176 bytes), registered at crates/ash-backend/src/lib.rs:314 behind ash-compute; port commit 5663631a (qh-before-qs fix, negative control recorded above).
- Gate evidence already recorded above: 2026-12-09 port gates EXIT 0 (cargo test q4k 8 passed; ash-llm crate 375 passed; fmt/clippy/docs:check 0 apart from pre-existing clippy-1.100 findings) and 2026-12-18 cargo test q4k_xl EXIT 0 (4 passed) plus rustfmt --check EXIT 0 — every Verification command has a recorded pass (isolated rustc harness superseded by wired crate tests).
- Box 4 amended/ticked: original no-build/no-commit scope superseded by subsequent wiring (Wiring note + Ported sections); all three behaviour boxes already ticked. No new cargo run in this docs-only sweep.
