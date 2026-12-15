# FEAT: PLE n-gram table (lazy-mapped) for ash qwen4

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the ~20.5B-parameter Per-Layer N-gram Embedding table (layer 2, `ngram_size: 3`, 16 lookups/token, conv kernel 4) is consumed through sparse host reads with bounded staging — never eagerly materialized — and the published IQ4_NL table layout plus lookup+conv composition matches a synthetic CPU proof.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` (34 unit + 6 e2e passed, 1 real-weight test ignored); `cargo test --locked -p honkbox-ash-backend --features ash-llm sparse_rows` (3 passed); `cargo test --locked -p honkbox-ash-backend --features ash-llm gguf_dequant` (11 + 2 passed); synthetic table fixture (small row count, same code path); memory-bound assertion test
Links: `.tmp/research/ash-moe-engram-cpu-offload-2026-12-11.md`; `.tmp/research/qwen4-support-2026-12-05.md` §1, §3 + §6 item 9; KV-spill precedent `TASK-llm-kv-spill-policy.md`; downstream consumer `FEAT-qwen4-ash-moe-cpu-offload.md`
Resources: full table never downloaded/bundled by CI — synthetic small-scale fixture only; real-table runs are operator-supplied, digest/source recorded; ties into KV-spill/mmap work

## Change

- N-gram hash/lookup path producing the 16 per-token row indices, then the
  gathered embedding + conv kernel-4 composition feeding layer 2.
- Storage: own the shared checkpoint-backed sparse row/range reader with
  checked `u64` offsets and caller-owned bounded staging. The routed-expert
  CPU-offload ticket reuses this reader; positioned `std::fs` reads are the
  correctness baseline and mmap is optional after measurement.
- Quantization: support the published IQ4_NL table layout through the GGUF
  dequant path. Other quantizations may refuse with a named unsupported error;
  IQ4_NL cannot be deferred while claiming compatibility with the published GGUF.

## Acceptance criteria

- [x] Synthetic table (small rows, same code path) matches CPU golden.
  (`qwen4_ple_table_gathers_sparse_iq4_nl_rows`: 64 IQ4_NL rows gathered through
  `PleTable` match the independent per-row decode golden.)
- [x] Memory bound proven: explicit staging/cache bytes stay within the declared
  bound independent of table rows; OS page-cache RSS is not presented as a
  deterministic allocation assertion.
  (`sparse_rows_keeps_no_tensor_payload`: a 100,000-row table keeps
  `size_of_val(&table) < 256` and reads through an 18-byte staging row;
  `qwen4_ple_table_gathers_sparse_iq4_nl_rows` asserts staging must hold exactly
  one row per index.)
- [x] 16 lookups/token + conv kernel 4 composition verified by hand-fixture.
  (`qwen4_ple_hash_matches_hand_computed_indices`: ngram 3 yields the gram-2 and
  gram-3 levels, 8 heads per gram = 16 lookups/token with hand-computed rows
  repeated across per-head offsets, plus EOS reset and a 2-gram window;
  `qwen4_ple_conv_is_causal_dilated_and_stateful`: kernel 4, dilation 3, chunked
  conv equals an independent scalar reference.)
- [x] IQ4_NL rows match an independent decode golden; every other unsupported
  type refuses with a named error (no silent fallback).
  (`gguf_dequant_iq4_nl_matches_independent_table_decode`; `PleTable::open`
  refuses F32 with "only IQ4_NL" in `qwen4_ple_table_gathers_sparse_iq4_nl_rows`,
  and the loader refuses a non-IQ4_NL table in
  `qwen4_loader_maps_ple_and_refuses_bad_tables`.)

## Landed

- `crates/ash-backend/src/llm/qwen4/ple.rs` (+ `ple/tests.rs`): `PleGeometry`
  (validated conv kernel/offsets/table bounds), `row_indices` (n-gram hash over
  per-gram mixed values), `PleTable` (sparse IQ4_NL row gather into
  caller-owned staging), `conv_silu` (causal, dilated, stateful), `apply`
  (gather + per-layer scale + conv + scaled add) and `PleState` (decode mirrors
  prefill exactly).
- `crates/ash-backend/src/checkpoint/sparse_rows.rs` (+ tests): metadata-sized
  sparse row reader over a GGUF tensor (any row in any order, byte ranges,
  checked offsets, bounds/overflow errors, file-change rejection, no payload
  residency).
- `crates/ash-backend/src/checkpoint/gguf_dequant.rs`: IQ4_NL tensor/row decode
  (18-byte blocks, f16 scale, 32-value table) and its payload layout arm.
- `crates/ash-backend/src/checkpoint/fixture.rs`: shared in-memory GGUF v3
  writer (`Scratch`, `Kv`, `Tensor`, `write_gguf`).
- `crates/ash-backend/src/llm/qwen4/loader.rs`: `per_layer_token_embd`
  (IQ4_NL only, indexed rows), `blk.<i>.ple_conv1d.weight`, `qwen4exp.ple.*`
  metadata (layers, ngram size, heads per ngram, conv kernel, eos id,
  per-layer embedding length, layer multipliers, head offsets, head vocab
  sizes) with range checks; PLE is restricted to linear-attention layers.
- `crates/ash-backend/src/llm/qwen4.rs`: PLE applied to the block input of each
  linear layer in prefill and decode (`Qwen4LayerWeights::ple`).
- Resources: PLE numerics read from the vendored llama.cpp at revision
  1c2adc75f (`vendor/llama-cpp-sys-4-0.12.0`), `src/models/qwen4exp.cpp`
  (`get_ple_*`); no CUDA text ported.
- Deferred: Vulkan/device proof of the PLE row gather and any real-table run
  (no-GPU directive in this lane; the real table stays operator-supplied with
  digest/source recorded). The sparse read is proven by the memory-demand test
  rather than a real-table run.

## Verified (2026-12-15, lane qwen4-qsa-fin-15)

- `cargo fmt --all -- --check` → EXIT 0.
- `cargo check --locked -p honkbox-ash-backend --features ash-llm` → EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` → EXIT 0:
  46 lib tests passed / 0 failed; `ash_qwen4_pipeline` 6 passed / 0 failed / 1 ignored.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm --lib sparse_rows`
  → EXIT 0: 3 passed / 0 failed.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm --lib gguf_dequant`
  → EXIT 0: 11 passed / 0 failed.
- Rebased onto master `4ad36e9d` (5 behind, clean rebase); gates rerun on the rebased tip.
