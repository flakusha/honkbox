# FEAT: Paged KV restore for over-budget prompt prefixes

Status: proposed
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: every prompt token stays in attention for the whole request, or the request fails by name; no silent truncation, fake restore, or diagnostic-snapshot-only claim. Wrapper/vendor constraints (whole-sequence `state_seq_*` only, `cell_count > n_ctx` rejected, `PARTIAL_ONLY` SWA/recurrent-only) and head-dim/flash-attn constraints must be addressed; tests are deterministic with stubs, no GPU/model.
Verification: `cargo test --locked -p honkbox-llm-worker --lib` with stub backends; no GGUF, GPU or download at ticket stage.
Links: `.tmp/intercom/REVIEW-llamacpp-vulkan-perf-2026-12-03.md` (BLOCKER-SPILL-RESTORE + resolution), `TASK-llm-kv-spill-policy.md`, `TASK-llm-prefix-kv-reuse.md`, `TASK-persistent-prompt-kv-cache-integration-for-llm-chat.md`, `TASK-llama-cpp-slot-save-load-hooks-in-llm-worker.md`, `TASK-managed-llama-server-persistent-cache.md`, `TASK-inference-cache-correctness.md`, `FEAT-llm-bounded-full-prompt-fallback.md`, `vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`, `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/llama-kv-cache.cpp:2305-2381,2521-2578`, `llama.h:889-911`
Resources: stub backend, temp spill dir; no GPU, checkpoint or model download

## Evidence

- The landed `DropOldest` contract is explicitly lossy: `crates/llm-worker/src/kv_spill.rs:24-33,63-89,160-162` and `crates/llm-worker/src/backend.rs:1160-1166,1182-1183,1258-1264`. The `SpillFile` snapshot is diagnostic only and is never read back.
- The wrapper exposes whole-sequence `state_seq_get_data_ext`/`state_seq_set_data_ext` only (`vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`); restore replaces a sequence state, it does not merge a prefix (`llama-context.cpp:3873-3910`, `llama-kv-cache.cpp:2305-2381`).
- Upstream rejects a state whose `cell_count` exceeds the target cache size (`llama-kv-cache.cpp:2521-2526`) and replays absolute token positions from the snapshot (`:2542-2578`), so a prefix larger than `n_ctx` cannot be restored into the same budgeted context.
- `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` covers SWA/recurrent caches only (`llama.h:910-911`, `llama-kv-cache.cpp:2239-2241,2320-2322`); there is no generic KV-spill paging flag.
- `state_seq_save_file`/`state_seq_load_file` carry token arrays (`llama.h:889-903`, `llama-context.cpp:3973-4025`), but full-prompt load needs a second context sized to the whole prompt, defeating the VRAM budget `DropOldest` exists to respect.
- Flash attention/head dims: wrapper `with_flash_attn_type`/getter (`context/params/advanced.rs:19-28`) and `Auto|Disabled|Enabled` (`context/params/types.rs:70-79`); default is upstream `AUTO` (`context/params/mod.rs:701-705`, `llama-context.cpp:4430`). Quantized V cache + `AUTO` upgrades to `ENABLED` (`:4541-4549`), and `n_embd_head_k/v % ggml_blck_size(type_k/v)` is enforced at context creation when flash attention is not disabled (`:4552-4572`). Forcing `Enabled` changes Grok/tensor-split behavior (`:4478-4495`). The wrapper exposes no per-layer head dims or cache block size (`vendor/llama-cpp-4-0.12.0/src/model.rs:1863-1866`), so a paged layout must satisfy divisibility without changing default behavior.

## Acceptance criteria

- [ ] All prompt tokens remain in attention for the full request, or the request fails with a named error identifying the unsupported prefix/budget; no partially attended successful response.
- [ ] No fake restore: a diagnostic `SpillFile` snapshot is never presented as restored KV. If only the diagnostic path is available, the request fails by name.
- [ ] The design names the vendor-layer change that satisfies the whole-sequence-only restore API, the `cell_count <= n_ctx` limit, the SWA/recurrent-only partial flag, and the head-dim/flash-attn divisibility constraint.
- [ ] Deterministic stub-backed tests cover restored-and-attended over-budget prefix, named refusal when restore is unavailable, and unchanged default `Refuse`.
- [ ] No silent truncation fallback when restore cannot be provided.

## Distinction from persistent-cache tickets

`TASK-persistent-prompt-kv-cache-integration-for-llm-chat.md`,
`TASK-llama-cpp-slot-save-load-hooks-in-llm-worker.md`,
`TASK-managed-llama-server-persistent-cache.md`,
`TASK-llm-prefix-kv-reuse.md` and `TASK-inference-cache-correctness.md` own
persistence and reuse of a resident prefix (save/load hooks, verified identity,
admission and bounded eviction). None restores tokens already dropped from
attention: this ticket requires full attention across the dropped prefix inside
a bounded context, not merely storing or reusing KV. Success is attention over
those tokens, not a cache hit or a restart-restore metric; no new response cache
or cross-request reuse is implied.

## Non-goals

Changing the landed lossy `DropOldest` contract, adding a second full-size context, or claiming a paged restore without attention-level evidence. See `FEAT-llm-bounded-full-prompt-fallback.md` for the alternative techniques.
