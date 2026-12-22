# FEAT: Ash LLM end-to-end decode (Qwen3.5 prefill + greedy decode on device)

Status: in progress
Priority: P0
Epic: epic-ash-llm-e2e
Owner: finalize-ash-e2e
Acceptance: `AshLlmPipeline` runs real Qwen3.5 prefill + token decode from loaded GGUF weights — `complete`/`complete_stream` finish a small chat request on-device without the placeholder error, `logits_topk` implemented, `abort` wired to the state runtime cancellation (currently a no-op); `backend_id()` stays `ash-llm`. Research action A2 — the actual Ash work of the epic.
Verification: `cargo test -p honkbox-ash-backend --features ash-llm`; opt-in ignored 9B fixture per `FEAT-ash-qwen35-dense.md` (`--include-ignored`, `HONKBOX_ASH_QWEN35_MODEL`)
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §1.1, §3 A2, §4 row 2; `crates/ash-backend/src/llm.rs` (placeholder `AshLlmPipeline`, every verb returns a named error); `crates/ash-backend/src/llm/qwen35.rs` + `qwen35/{attention,decode}`, `state/`, `sampling/` (real kernels); `crates/ash-backend/src/` stub dirs `gguf_reader_stub/`, `q4k_stub/`, `q4k_xl_stub/` (weight loading stub-only, only Q8_0 dequant real); `FEAT-ash-qwen35-dense.md:85` (unchecked 9B gate box); `TASK-ash-gguf-reader.md`, `TASK-ash-gguf-dequant.md`, `TASK-ash-gguf-q8_0-dequant.md`, `TASK-ash-llm-evidence-integration.md`
Resources: GPU opt-in only via `--include-ignored`; local fixture via `HONKBOX_ASH_QWEN35_MODEL` (digest/license-verified manifest, exclusive device lease); lavapipe only for synthetic tests; no CI downloads

## Change

- Wire `llm::qwen35::prefill` + `Qwen35DenseState` token decode + `project_logits` behind `AshLlmPipeline`: implement `complete`/`complete_stream` (greedy or the landed deterministic sampling contract), `logits_topk`, and cancellation/abort.
- Unblock GGUF weight loading: Qwen3.5-9B fixtures are Q4_K_M while only Q8_0 dequant exists — needs `TASK-ash-gguf-reader` + Q4_K dequant, or restrict fixtures to Q8_0/F32 artifacts.
- Extends (does not duplicate) `FEAT-ash-qwen35-dense.md` and `TASK-ash-llm-evidence-integration.md`.

## Acceptance criteria

- [x] `AshLlmPipeline::complete` finishes a small chat request without the placeholder error (synthetic `qwen35` GGUF bundle; real-model leg blocked, see Outcome).
- [x] `complete_stream` emits tokens incrementally; cancel mid-stream stops work via the state runtime (abort no longer a no-op).
- [x] `logits_topk` produces a dump matching the deterministic contract.
- [x] `backend_id()` remains `ash-llm`; `/v1/chat` flows unchanged at the `Arc<dyn LlmPipeline>` seam (`crates/server/src/backends.rs:99`).
- [ ] The three criteria above hold for the real Qwen3.5-9B Q4_K_M artifact on-device at a usable tok/s (functionally verified 2026-12-22, perf-blocked; see Outcome).

## Outcome

Landed 2026-12-03 (decision: pipeline plumbing fully implemented; the real-model
leg stays blocked):

- `crates/ash-backend/src/llm/qwen35/loader.rs`: `qwen35::loader::load(path)` reads a
  `general.architecture = "qwen35"` GGUF through the shared strict `GgufMap` reader,
  derives `Qwen35Geometry` from `qwen35.*` metadata, materializes `Qwen35DenseWeights`
  as f32 (GGUF `ne` order transposed into the reference's row-major `[in, out]`;
  `ffn_gate` + `ffn_up` fused into `[hidden, 2 * ffn]`; every tensor carries the
  GGUF `.weight` suffix and the untied `output.weight` becomes `[hidden, vocab]`),
  and reads the tokenizer from
  two string metadata keys `honkbox.ash.tokenizer` (Unigram asset JSON) and
  `honkbox.ash.tokenizer_metadata`. Every rejection is a named `LlmError::Load`.
- `crates/ash-backend/src/llm.rs`: `AshLlmPipeline::load(path, device)` replaces the
  device-only placeholder. `complete`, `complete_stream` and
  `complete_stream_cancellable` render the bundle chat template, prefill through
  `Qwen35DenseState::decode_chunk`, decode with `decode_token`, sample with the
  deterministic Ash sampler and stream decoded pieces; `logits_topk` emits the
  dump contract (logit-descending, lower-id ties, greedy `sampled`, early EOG stop);
  `abort()` bumps a generation counter that every in-flight request folds into its
  checkpoint `RequestCancel`, so cancel and abort both return `LlmError::Cancelled`
  and never a partial reply as `Ok`. `backend_id()` stays `ash-llm`.
- `crates/server/src/backends.rs`: the `LlmBackend::Ash` arm now loads the resolved
  GGUF instead of constructing the device-only placeholder.
- `crates/ash-backend/tests/ash_llm_pipeline.rs`: generated synthetic bundle (hidden 8,
  two heads, 3:1 rhythm, 17-token Unigram vocabulary, deterministic LCG weights) proves
  stream/non-stream agreement and determinism, seeded reproducibility, dump-vs-`qwen35::logits`
  agreement, cancel/abort at the next checkpoint, EOS stop, and the loader rejections
  (missing tokenizer bundle, foreign architecture, Q6_K dtype).
- `crates/ash-backend/src/llm/qwen35/output.rs`: a tied output head is now the
  dot product with each `[vocab, hidden]` embedding row; it previously fed the
  embedding table into the `[hidden, vocab]` matrix product, which is only
  correct for a square vocabulary. The scalar reference in `qwen35/tests.rs`
  follows the same rule.
- Execution is the portable host-side Qwen3.5 reference math; the bound `VulkanDevice`
  is where the kernel slices that replace it will run. No stub, no faked output.

Real-model leg — exact blockers (operator decision 2026-12-03: do not build a
CPU streaming f32 reference; the on-device tok/s acceptance is met once quantized
GPU kernels land):

1. **Q6_K decode now exists; the residual refusal is shape, not dtype.**
   `checkpoint::decode_q6_k` landed (`crates/ash-backend/src/checkpoint/gguf_dequant.rs:250`,
   commit 982db2b8) and the shared storage table admits dtype 14
   (`gguf_dequant.rs:45`, `14 => (Q6_K_VALUES=256, Q6_K_BYTES=210)`), so the
   earlier "Q6_K unsupported" statement is stale. The local Qwen3.5-9B Q4_K_M
   GGUF still carries Q6_K tensors (dtype 14) including `output.weight` and every
   `ffn_down`; a vocab-sized `output.weight` is not a multiple of the 256-value
   Q6_K block, so the loader still refuses it by the block-multiple check
   (`crates/ash-backend/tests/ash_llm_pipeline.rs:586-593` expects the
   `not a multiple` refusal for `output_dtype: 14`). The remaining work is the
   vocab-row Q6_K shape plus a real-artifact run → `TASK-ash-gguf-dequant.md`.
2. **The GDN reference is partially closed but still cannot represent the real
   operator.** Commit c8526d21 (`feat(ash): complete GDN reference weights and
   recurrence`) landed `ssm_a`, `ssm_dt.bias` and the conv1d weights/bias, and
   the per-head decay/step-size recurrence and conv window order are now
   implemented and unit-tested on synthetic tensors (see below). What is still
   missing: `ssm_norm` (the gated output norm) — no `ssm_norm` symbol exists
   anywhere under `crates/ash-backend/src/llm/` — and there are no real weights to
   validate against. The 9B gate of `FEAT-ash-qwen35-dense.md` is unchecked
   (never validated on real weights) → `FEAT-ash-qwen35-dense.md`.
3. **f32 weights do not fit and quantized kernels do not exist.** 9B params as f32
   is ~38 GB, above the 24 GB RX 7900 XTX and the ~20 GB available host RAM; the only
   compute path is the CPU scalar reference, and quantized GPU matmul is a kernel-epic
   dependency (`EPIC-ash-native-families.md`;
   `.tmp/research/ash-performance-extras-2026-11-24.md` tiled GEMM / paged KV items,
   `TASK-ash-vulkan-coopmat-baseline.md`).

Next: land 1–3, then run `bun run test:ash:llm:parity`
(`TASK-ash-llm-kld-parity.md`, `TASK-ash-llm-token-agreement.md`) and the
`TASK-ash-llm-bench-soak.md` harness against `--llm-backend ash` on the 9B artifact.

## Ported (2026-12-09)

Ported the tokenizer-hygiene residuals of `e96d1217` + `b82f132c` from
`feat/ash-llm-e2e-decode` onto `port/ash-q4k-tokenizer-hygiene-2026-12-09`:
FNV `wrapping_mul` + regression test + failed-store test fix + chat-template
zero/fills-context prompt guards (commit `9e25617`). Negative control (bare
`*`): 4 pipeline_cache tests FAILED "attempt to multiply with overflow" at
pipeline_cache.rs:67; restored EXIT 0 (6 passed). Tokenizer gate
`cargo test --locked -p honkbox-ash-backend --features ash-llm tokenizer`
EXIT 0 (20 passed / 0 failed); full ash-llm crate EXIT 0 (375 passed /
0 failed). The gguf_bpe.rs/tokenizer.rs halves of `b82f132c` were already on
master; master has no FNV hash in gguf_bpe.rs, so those hunks were
inapplicable. Also fixed the pre-existing `--features ash-llm` compile break
(E0599, two Qwen35GdnState `.len()` calls in llm/qwen35/tests.rs from
`5af01c54`, commit `4d2e6b2`). Clippy only pre-existing device.rs:273 /
pipeline_cache.rs:171 findings; fmt 0; docs:check 0.

Device-budget loader ported from aedac858 to
port/ash-dequant-budget-parity-2026-12-09 (stacked on the tokenizer-hygiene
branch): commit 61779419 — load_with_budget wraps the flat load(),
DEVICE_BUDGET_BYTES 24 GiB, weights_bytes tally, gib/check_budget, budget
tests (2 passed). Q5_K/Q6_K decode landed as 2a9369b0 (see
TASK-ash-gguf-dequant.md); its tokens() test renames merged with the
same fix here. Slice 3 (SD numeric parity harness fe2ca0f0) NOT ported —
run budget exhausted.

## GDN reference completion (2026-12-14)

- `Qwen35GdnWeights` (`crates/ash-backend/src/llm/qwen35.rs`) now carries `a`
  (`ssm_a`, per head), `dt` (`ssm_dt.bias`, per head) and `conv_bias` (optional
  `ssm_conv1d.bias`, zeros when absent), plus the existing qkv/conv/gate/beta/
  alpha/out. The loader (`qwen35/loader.rs`) maps all of them with exact shape
  checks.
- The recurrence follows the vendored llama.cpp GDN kernel: per head
  `decay = exp(a * softplus(alpha_head_mean + dt))`, state
  `S = decay * S`, `delta = beta * (v - S k)`, `S += k delta`, read
  `= S q / sqrt(head_dim) * silu(gate)`; the causal conv output is now
  `silu(conv + conv_bias)` before the q/k/v split.
- New focused tests: `qwen35_gdn_one_step_update_matches_hand_computation`,
  `qwen35_gdn_decay_is_applied_per_head`, `qwen35_gdn_dt_bias_shifts_step_size`,
  `qwen35_gdn_conv_window_uses_kernel_taps_in_order`.
- Verified only on synthetic tensors: `cargo test -p honkbox-ash-backend
  --features ash-llm qwen35` (40 passed, 1 ignored), `cargo check` and scoped
  `cargo clippy -D warnings` 0 errors, `cargo fmt --check` 0. Not verified on real
  Qwen3.5 weights (no model download); `ssm_norm` remains unimplemented.

## Landed state (2026-12-16)

Re-checked against `feat/ash-vulkan-codegen-2026-12-16` @ `63ddd768` (branch not
finalized/pushed at note time):

- Commits `9ba8614b` (scan-derived SPIR-V list + unicode table regen),
  `af27234e` (GPU lm-head for `ash-llm`, whisper patch 2201), `ca1b9763`
  (dense-projection GPU twins + cached lm-head) and `63ddd768` (`Session` body
  decode on GPU projections).
- `AshLlmPipeline` loads a `qwen35` GGUF only. `Session` runs
  `decode_chunk_gpu`/`decode_token_gpu` through a device-bound `MatMul`
  (`llm.rs:199`, `:236`), and the lm-head is a cached `PreparedMatMul`
  (`llm.rs:25`, `:183`).
- Gates on `63ddd768`: `cargo test --features ash-llm` 643 passed / 8 ignored;
  the three integration harnesses 59 passed on a real Vulkan device; clippy
  `-D warnings` and rustfmt 0.
- Still host-side in the decode path: embedding gather, rms_norm/qk_norm, RoPE,
  sigmoid gating/beta, attention masking + softmax + KV expansion, GDN
  delta-rule scan/short-conv/state bookkeeping, residual adds, sampler.
- Still open and unmeasured: the real Qwen3.5-9B Q4_K_M leg (the line 24 box
  stays unchecked), and `ssm_norm` still has no symbol under
  `crates/ash-backend/src/llm/`.

## Real-model probe (2026-12-22, wave2 closeout)

Master `3c68365a` + wave2 sd15-spec work, server built
`--features ash-sd,ash-llm` into `/tmp/honkbox/cargo-e2e`, binary copied to
`/tmp/honkbox/honkbox-ash-wave2`, blob
`llm:hub/models--llmfan46--Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF/snapshots/b93c15ba249eab3e624576411621d1d1d4696973/Qwen3.5-9B-Ultra-Uncensored-Heretic-Q4_K_M.gguf`
(5,527,953,952 B):

- Eager load to healthy: ~89 s; RSS at health 10,148,180 KB (~9.7 GiB),
  inside the 24 GiB device budget (wave-E packed residency holds).
- Streaming chat, prompt 16 tok: **64 completion tokens in 495 s wall
  (~0.13 tok/s incl. prefill), finish_reason `length`, coherent output**
  (`<think>` reasoning: "Determine Key Information/Themes..." for a moon
  paragraph prompt). A 128-token non-streaming attempt did not finish
  inside a 240 s window.
- Verdict: functionally PASS on the real artifact (load, prefill, decode,
  sampling, coherent text, RSS within budget) but **not a usable tok/s**
  (~7.7 s/token), so the line-24 box stays unchecked. No minimal defect
  was evidenced without profiling the per-token GPU-dispatch/host-slice
  split; next step is a decode profile (per-projection dispatch + upload
  vs host GDN/attention/norm time per token), not a speculative fix.
  Evidence: `.tmp/intercom/FIXED-wave2-ashcloseout-2026-12-22.md`.
