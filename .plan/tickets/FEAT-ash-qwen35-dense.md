# FEAT: Ash Qwen3.5 dense hybrid text proof

Status: in progress
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: synthetic CPU-reference tests prove one Qwen3.5 Gated DeltaNet state step, one gated-attention/KV block, and a dense 3:1 motif through finite reference logits; a metadata-driven dense 9B gate admits only a verified user artifact and records an opt-in single-device logits comparison without adding sampling or claiming family availability.
Verification: `TMPDIR="$(mktemp -d "$PWD/.tmp/ash-qwen35-dense.XXXXXX")" cargo test --locked -p honkbox-ash-backend --features ash-llm qwen35`; the isolated ignored-checkpoint command in `## Verification`; `bun scripts/check-ash-provenance.ts`.
Links: `.tmp/research/ash-qwen35plus-implementation-candidate-2026-11-25.md` §§4–9; `.tmp/research/ash-family-implementation-index-2026-11-25.md` §4 S1–S6 and §6; `crates/ash-backend/src/attention.rs`; `crates/ash-backend/src/llm.rs`; `crates/ash-backend/src/model.rs`; `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/src/models/qwen35.cpp`; `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/src/models/delta-net-base.cpp`.
Resources: bounded synthetic f32 tensors; unique gitignored `.tmp/ash-qwen35-dense.*` directories; read-only user GGUF plus reference manifest with recorded SHA-256/license; one private test-only device selector and exclusive single-device lease; no download, bundled weights, fixed port, database, shared cache or multi-GPU.

## Verified 2026-11-25

- **[FACT]** Ash has multi-head attention with an additive `run_masked`, but no causal-mask builder, GQA/cache layout, gate, persistent KV, Gated DeltaNet, recurrence or LLM sampler (`attention.rs:9-29,64-148`; `model.rs:13-44`).
- **[FACT]** `AshLlmPipeline` implements the worker trait but every completion returns a named `Load` error; it emits no token (`llm.rs:29-79`). `CheckpointMap` reads safetensors, not GGUF (`checkpoint.rs:90-195`; `sd.rs:142-175`).
- **[FACT]** Research identifies Qwen3.5-9B as dense `qwen35`: hidden 4096, 32 layers, eight `(GDN, GDN, GDN, gated attention)` motifs, padded vocabulary 248,320 and native context 262,144. These are research facts, not inspected user-checkpoint shapes.
- **[FACT]** The smallest research slice is one synthetic GDN state step plus one gated-attention/KV block. Token and chunk recurrence must agree at lengths 1, 2, 63, 64 and 65 before a dense graph is assembled.
- **[UNKNOWN]** Exact user-GGUF metadata, tensor names/shapes, quant types, tokenizer arrays, numerical tolerances, real-checkpoint quality, throughput and peak bytes. Recheck model-card and pinned-source facts at implementation start.

## Verified 2026-11-29

- **[FACT]** The rebased branch contains shared Ash decoder/state/sampling primitives, the Qwen3.5 tokenizer profile, Gated DeltaNet and gated-attention prefill math, and a synthetic dense 3:1 prefill graph. `AshLlmPipeline` still has no native model execution path.
- **[FACT]** This slice adds caller-owned GDN convolution plus recurrent-matrix state and one-row decode. Deterministic CPU tests compare decode against full prefill at T=1,2,3,4,63,64,65, cover masked rows, and prove context overflow leaves state unchanged.

- **[FACT]** Focused verification passed: `cargo fmt --all -- --check` and `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen35` (10 passed, 0 failed, 1 opt-in real fixture ignored).
- **[UNKNOWN]** GDN cancellation/save/restore/rewind isolation, metadata-driven 9B admission and real-checkpoint parity remain unmeasured. The first acceptance checkbox stays open until those GDN state-lifecycle proofs land.

## Verified 2026-11-30

- **[FACT]** Rebased `feat-ash-modern-inference-next` onto `feat/ash-modern-model-path` at `d1704d1`; the sampler and GDN commits replayed as `2859686` and `18fea3d`.
- **[FACT]** Added `Qwen35AttentionState` over shared `SequenceState`: GQA K/V append, causal mask reuse, sigmoid gate, exact prefill/decode equivalence at T=1,2,17, trailing-padding parity, context errors, cancellation rollback, deep-copy isolation, rewind and clear.
- **[FACT]** Focused verification passed: `cargo fmt --all -- --check` and `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen35` (16 passed, 0 failed, 1 opt-in real fixture ignored).

- **[FACT]** Scoped Ash library Clippy passed with `--no-deps -D warnings`. Full dependency/test-target Clippy remains blocked by pre-existing `honkbox-llm-worker/load_plan.rs` and `moss_flow.rs`/`moss_image.rs` findings.

- **[FACT]** Added tied/untied Qwen3.5 output-head projection and a scalar dense 3:1 reference. Tests prove `[tokens, vocab]` logits, finite values, top-1 agreement, relative L2 `<= 1e-4`, max absolute error `<= 1e-3 * max(1, max_abs_reference)`, and named malformed/non-finite output-head rejection. Optional real-fixture `output_head` deserialization preserves existing hidden-row fixtures.
- **[FACT]** Focused verification passed: fmt clean; Qwen3.5 gate 18 passed / 0 failed / 1 opt-in fixture ignored; affected MOSS integration tests 12 passed / 0 failed; Ash-library Clippy `--no-deps -D warnings` clean.

- **[FACT]** GDN lifecycle now delegates exact snapshots, copy, rewind and clear to shared `SequenceState`; decode validates geometry/weights/state before mutation and rolls back cancellation, context overflow and non-finite inputs. Tests cover kernel-one history, save/restore, sibling isolation and all researched token boundaries.
- **[FACT]** Added `Qwen35DenseState` token/chunk decode over the same RMSNorm, RoPE, residual and SwiGLU path as prefill, plus shared `project_logits`. Tied/untied tests prove exact full-prefill, chunked and token-decode hidden/logit parity, whole-chunk rollback, copy/rewind/clear isolation, cancellation and context limits.
- **[FACT]** Focused verification passed on the configured `/tmp/cargo` target: fmt clean; Qwen3.5 25 passed / 0 failed / 1 opt-in real fixture ignored; affected MOSS integration tests 12 passed / 0 failed; Ash-library Clippy `--no-deps -D warnings` clean.

## Dependencies

- `TASK-ash-native-families-index.md` owns S1–S6 ordering and family scope.
- `TASK-ash-decoder-ops.md` supplies RMSNorm, RoPE, SwiGLU, per-head QK norm and one-shot causal short convolution. It does not supply rolling convolution or recurrent state.
- `TASK-ash-autoregressive-state.md` supplies sequence-scoped KV, convolution-ring and matrix-state allocation/lifetime, append/rewind/copy/clear and isolation proofs.
- `TASK-ash-tokenizer-framework.md` is consumed for the `qwen35` profile: exact IDs, byte spans, special-token policy and supported chat rendering. This ticket adds no second tokenizer.
- The real 9B gate additionally consumes `TASK-ash-gguf-reader.md`, `TASK-ash-gguf-dequant.md`, existing provenance/license gates and `TASK-inference-cache-correctness.md` byte planning. Synthetic block proofs do not wait for weights.
- Existing Ash correctness, verification, selection and readiness tickets remain release dependencies; this ticket does not move their scope.

## Change

### 1. Metadata and bounded synthetic geometry

- Add a `qwen35` manifest adapter at the future `crates/ash-backend/src/llm/qwen35.rs`. Derive layer kinds, widths, heads, head dimensions, RoPE sections, convolution kernel/state sizes and required tensor roles from validated metadata; reject wrong architecture, missing roles, unsupported dtype, overflow and unresolved artifact identity before device/payload work.
- Use tiny deterministic dimensions for CI, including GQA, non-multiple/tail widths and both tied/untied output-head cases. A synthetic manifest may declare the researched 9B geometry for validation, but normal tests must not allocate a 9B model.
- Keep the 3:1 layer schedule data-driven. Do not infer architecture, readiness or quant support from a filename or marketing name.

### 2. Gated DeltaNet state proof

- Compose shared projections, short convolution, SiLU, L2-normalized Q/K, decay/delta recurrence, gated output normalization and output projection. Follow the pinned `delta-net-base` state orientation; do not transpose by guesswork.
- Prove one token updates convolution and matrix state exactly once. Compare token-by-token execution with an independent chunk reference at T=1,2,63,64,65 using the research recurrence and `q` scaled by `1/sqrt(D_k)`.
- Prove prefill/decode equivalence, context-boundary errors, cancellation between steps, save/restore, rewind/clear and two-sequence non-aliasing. Wrong state shapes and non-finite inputs fail before dispatch.

### 3. Gated-attention/KV block proof

- Compose joint Q/gate projection and split, per-head Q/K RMSNorm, text MRoPE, GQA K/V layout, causal masking, scaled softmax, sigmoid gate and output projection.
- Compare cached append-only decode with full recomputation for one/many heads and sequence lengths 1,2,17. Cover the context boundary, cancellation, wrong cache shape and a second sequence; no cross-request reuse.
- Reuse the shared attention, state and decoder ops. Add only the Qwen-specific composition and metadata mapping.

### 4. Dense motif and 9B text gate

- Assemble embedding, two pre-norm residuals per layer, three GDN layers plus one gated-attention layer, final RMSNorm and output head. Compare finite synthetic logits, shape and top-1 IDs with an independent scalar CPU reference.
- For f32 synthetic parity require finite outputs, relative L2 error `<= 1e-4` and max absolute error `<= 1e-3 * max(1, max_abs_reference)`; record actual errors. Real-checkpoint tolerances stay **[UNKNOWN]** until fixed with the supplied pinned reference, and an unset tolerance fails rather than inventing a pass.
- The ignored 9B test verifies every required artifact digest/license, acquires the exclusive single-device lease before device creation, loads one user Q4_K_M text artifact with capped context, and compares a fixed prompt prefill plus bounded greedy-token reference. It records logits shape/finite status/digest/top-1, token IDs, timings, planned demand, peak bytes, device/driver and source pins under its private output directory.
- Greedy token selection in this gate is a comparison mechanism, not a sampler implementation. Streaming, stop rules, tools and worker integration belong to `TASK-ash-sampling-contract.md`.

## Acceptance criteria

- [x] CPU tests prove one GDN state step and token/chunk equivalence at all five boundary lengths, including state isolation and cancellation.
- [x] CPU tests prove gated attention/KV append against full recomputation, GQA, causal masking, gate application and named shape/context errors.
- [x] A tiny dense 3:1 motif produces finite CPU-reference logits and correct output-head geometry without external assets.
- [ ] The 9B manifest gate derives geometry from metadata and rejects wrong architecture, missing tensors, unsupported dtype, overflow and unresolved license/identity before allocation.
- [ ] The ignored real test verifies recorded SHA-256/license, uses one exclusive device lease and emits bounded comparison evidence; absence of a user artifact leaves real parity explicitly unmeasured, never passed.
- [ ] Normal CI contains no real weights, downloads, device lease, model execution or performance/availability claim.

## Verification

```sh
tmp="$(mktemp -d "$PWD/.tmp/ash-qwen35-dense.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
TMPDIR="$tmp" cargo test --locked -p honkbox-ash-backend \
  --features ash-llm qwen35
bun scripts/check-ash-provenance.ts

# Opt-in only; run alone on an idle GPU host, never in CI.
evidence="$(mktemp -d "$PWD/.tmp/ash-qwen35-real.XXXXXX")"
HONKBOX_ASH_QWEN35_MODEL=/read-only/qwen35-9b-q4_k_m.gguf \
HONKBOX_ASH_QWEN35_MODEL_SHA256=<recorded-sha256> \
HONKBOX_ASH_QWEN35_LICENSE=/read-only/qwen35-license.txt \
HONKBOX_ASH_QWEN35_REFERENCE=/read-only/qwen35-reference.json \
HONKBOX_ASH_QWEN35_DEVICE_INDEX=0 \
HONKBOX_ASH_QWEN35_DEVICE_LEASE="$evidence/device.lease" \
HONKBOX_ASH_QWEN35_EVIDENCE_OUT="$evidence/evidence.json" \
TMPDIR="$evidence" cargo test --locked -p honkbox-ash-backend \
  --features ash-llm --test qwen35_dense_real \
  -- --ignored --nocapture --test-threads=1
```

The reference manifest must name its generator command, source/build pin, artifact digests, fixed prompt, context, seed and declared tolerances. Normal tests run in parallel: each owns a unique temp directory and deterministic cleanup, with no shared globals or ordering dependence. Only the ignored hardware test serializes on its exclusive device lease. Archive `evidence.json` before removing `$evidence`; no command here was run during planning.

## Non-goals

Qwen3.6-35B-A3B MoE routing, Qwen3.8-27B execution, MTP/speculative decoding, vision/video/projectors, audio, 122B-class models, CPU-expert offload, expert streaming, multi-GPU, production token sampling/chat routes, new GGUF/tokenizer/cache/residency/registry mechanisms, automatic downloads/conversion, bundled weights/tokenizers, quality/throughput/VRAM claims or public Ash availability.

## Landed state (2026-12-16)

Re-checked against `feat/ash-vulkan-codegen-2026-12-16` @ `63ddd768`:

- The GPU prefill twin `prefill_gpu` (`llm/qwen35.rs:1238`) and the
  `Qwen35DenseState` GPU decode paths (`llm/qwen35/decode.rs:132`, `:160`) are
  landed and parity-tested against the CPU oracle (`llm/qwen35/tests.rs:1087`).
- `Session` body decode now dispatches GPU projections and the lm-head is a
  cached `PreparedMatMul` (commits `ca1b9763`, `63ddd768`).
- Boxes at lines 84-86 stay unchecked: no 9B manifest gate was run, no real
  artifact was executed, and this lane did not verify the no-real-weights CI
  claim. `ssm_norm` remains unimplemented (no symbol under
  `crates/ash-backend/src/llm/`).


git issue: bd565cd
