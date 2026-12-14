# FEAT: Qwen4 QSA indexer + sparse attention pack (ash)

Status: In Progress
**Scope:** QSA indexer + sparse attention pack for the qwen4 family
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the Qwen Sparse Attention indexer (token groups of 4 compressed, ≤512-group top-k selection, gather ≤2048+3 selected tokens) and the sparse-FA consumer over the selected set are proven on Vulkan with a synthetic fixture matching an independent CPU golden; mask/causality tests pass.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` (26 unit + 6 e2e passed, 1 real-weight test ignored); synthetic fixture CPU golden; causality/mask unit tests; GPU opt-in only via `--include-ignored` (no Vulkan/lavapipe proof in this lane: no-GPU directive)
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (`indexer_*` fields, groups of 4, ≤512 groups), §2 (lightning indexer in `qwen4exp`), §4 (kernel references: vLLM https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B, SGLang https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B, oMLX Metal kernels) + §6 item 7
Resources: reference numerics read from the vendored llama.cpp at revision 1c2adc75f (`vendor/llama-cpp-sys-4-0.12.0`): `src/models/qwen4exp.cpp` (`build_qsa_sel`, indexer rope via `get_rope_params_indexer`), `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_lightning_indexer`), `src/llama-kv-cache.cpp` (`llama_kv_cache::set_input_kpool`); no CUDA text ported; synthetic fixtures only

## Change

- Indexer kernels: group-of-4 compression projection, top-k over ≤512 group
  scores, selected-token gather (≤2048 + tail group) building the sparse mask.
- Sparse attention consumer over the gathered set, composing with the
  qwen4 skeleton's QSA slot and qwen35 KV machinery.
- CPU golden fixture per stage (compress → top-k → gather → attend) with
  documented bit-tolerance vs the reference numerics.

## Acceptance criteria

- [x] Compress/top-k/gather kernels match CPU golden within documented tolerance.
  (`qwen4_qsa_pool_means_and_rotation_hand_computed`, `qwen4_qsa_scores_rectify_and_scale`,
  `qwen4_qsa_top_pools_order_and_ties`, `qwen4_qsa_gather_selected_then_tail`,
  `qwen4_qsa_mask_row_keeps_gathered_cells`; the attend stage is checked against the
  dense Qwen3.5 attention bit for bit until a key is dropped:
  `qwen4_qsa_attend_matches_dense_attention_until_a_key_is_dropped`, and prefill equals
  token decode: `qwen4_qsa_prefill_matches_token_decode`.)
- [x] Causality: no selected token attends to a future position (mask test).
  (`qwen4_qsa_selection_never_reaches_own_group_or_future`; every gathered cell is
  `<= position`, the query's own group is never selected whole, and each kept mask
  entry is a gathered cell.)
- [x] Group-boundary case at exactly 512 groups / 2048 tokens passes.
  (`qwen4_qsa_group_boundary_512`: 512 pools of 4 + full tail = 2052 entries at the first
  token of the 513th group, short tail one token earlier, 511 visible pools at the last
  token of the 512th group, and a 513th group rejected by `QsaGeometry::validate`.)
- [x] Reference kernel sources cited with revision in this ticket.
  (llama.cpp 1c2adc75f via `vendor/llama-cpp-sys-4-0.12.0`, see Resources.)

## Landed

- `crates/ash-backend/src/llm/qwen4/qsa.rs` (+ `qsa/tests.rs`): indexer kernels
  (`pool_means`, `rotate_pool`, `score_pools`, `top_pools`, `gather_cells`,
  `mask_row`), `QsaIndexerState` (incremental pools, exact rewind), `QsaState`
  (Qwen3.5 KV cache + indexer cache, atomic attend) and `prefill`.
- `crates/ash-backend/src/llm/qwen35/attention.rs`: `append_masked` runs the gated
  attention under a caller-supplied additive mask row; `append` delegates with the
  causal mask.
- `crates/ash-backend/src/llm/qwen4.rs`: `qsa` geometry field, per-QSA-layer indexer
  weights, `Qwen4LayerState::Qsa(QsaState)`, prefill/decode routed through QSA.
- `crates/ash-backend/src/llm/qwen4/loader.rs`: metadata-derived QSA geometry and
  `blk.<i>.indexer_{q,k,q_norm,k_norm}.weight` tensors.
- Synthetic `qwen4exp` GGUF e2e fixture extended with the indexer metadata/tensors
  (`crates/ash-backend/tests/ash_qwen4_pipeline.rs`).
- Deferred: Vulkan/device proof of the sparse consumer (no-GPU directive in this lane);
  the consumer is proven on CPU against the dense Qwen3.5 attention path.
- MTP draft block: `crates/ash-backend/src/llm/qwen4/mtp.rs` (+ `mtp/tests.rs`)
  and `mtp_layer` in `qwen4/loader.rs` load the optional `blk.<layers>.nextn.*`
  sidecar (`enorm`, `hnorm`, `eh_proj`, `hc_head`, one QSA block, optional
  `mtp.rope_theta` defaulting to 10M). `MtpState` runs the draft block over
  shared token input plus target hidden; `MtpPolicy`/`MtpAdmission` refuse by
  name when the sidecar is absent; `draft_and_verify` drafts `n_draft_max`
  tokens, verifies them against the greedy target, commits the accepted prefix
  and returns acceptance counters. Proofs: loader mapping + named refusal,
  weights validation, draft/verify agreement with the plain greedy
  continuation (accepted = longest agreeing prefix), golden acceptance counts
  (3/3 and 0/3) and interleaved-request isolation.

