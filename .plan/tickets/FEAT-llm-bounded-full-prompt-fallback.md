# FEAT: Bounded full-prompt fallback (CPU replay / chunked-prefix attention)

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: FEAT-llm-paged-kv-restore implementation lane (epic-llm-expansion)
Acceptance: a decision gate first records whether bounded CPU full-context replay or chunked-prefix attention preserves full-prompt semantics inside `[models] vram_budget_bytes`; no prompt token is silently dropped, and implementation starts only after the gate records the chosen technique, VRAM ceiling and latency budget.
Verification: decision record only at this stage; implementation-time tests are stub-backed (`cargo test --locked -p honkbox-llm-worker --lib`), no GPU/model required for the decision.
Links: `.tmp/intercom/REVIEW-llamacpp-vulkan-perf-2026-12-03.md` (BLOCKER-SPILL-RESTORE resolution), `FEAT-llm-paged-kv-restore.md`, `TASK-llm-kv-spill-policy.md`, `TASK-llm-bench-harness.md`, `FEAT-ash-llm-host-kv-attention-streaming.md`, `.tmp/research/llm-runtime-memory-2026-11-25.md`
Resources: existing review/research docs and harness design; no GPU, model download or implementation at ticket stage

## Decision gate

`DropOldest` respects the VRAM budget by permanently dropping the oldest prompt tokens; the review confirms the wrapper has no generic prefix-restore path (`vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`, `llama-kv-cache.cpp:2521-2526,2239-2241`). Before any code, record one of these choices and its measured or bounded costs:

- **Bounded CPU full-context replay:** use the whole-prompt state path (`llama.h:889-903`, `llama-context.cpp:3973-4025`) with a host/CPU-sized context and replay into the request context. Keeps full-prompt attention without a vendor attention rewrite, but host memory scales with prompt length × KV bytes/token, full prefill replay adds latency, and transfers must stay inside `[models] vram_budget_bytes`. Prove the bound before choosing.
- **Chunked-prefix attention:** keep bounded resident KV windows and stream attention over host-held prefix KV (precedent: `FEAT-ash-llm-host-kv-attention-streaming.md`, `TASK-llm-prefix-kv-reuse.md`). Smaller resident KV, but requires vendor attention/paging work, pays per-window bandwidth/latency, and still must satisfy the head-dim/flash-attn divisibility constraints recorded in `FEAT-llm-paged-kv-restore.md`.

The gate must name the VRAM ceiling, latency budget, refusal path when the bound cannot be met, and an owner. Default `Refuse` and the landed `DropOldest` contract stay unchanged until the gate passes. No implementation, no silent truncation, and no perf claim without `TASK-llm-bench-harness.md` evidence.

## Decision gate record (2026-12-11)

**Chosen technique: chunked-prefix attention — conditionally, and it is the only candidate that can preserve full-prompt semantics inside `vram_budget_bytes`. Bounded CPU full-context replay is rejected on an arithmetic bound, not a perf claim.**

- **Replay bound (rejected):** a whole-prompt CPU replay context holds the full prompt KV on the host, and the wrapper restore (`state_seq_set_data_ext`, `vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`) is whole-sequence replace, so the transfer into the budgeted request context carries that same KV byte count. Over-budget is defined by full-prompt KV > `vram_budget_bytes`, so the replay transfer exceeds the budget exactly when a fallback is needed — replay is unsound by construction (`crates/llm-worker/src/bounded_prompt.rs::cpu_replay_bound_is_sound`, proven by test `replay_bound_is_unsound_exactly_when_the_prompt_is_over_budget`).
- **Chunked-prefix (chosen, gated):** a resident KV window sized by the budget (`vram_budget_bytes / kv_cache_bytes_per_token`, at least 1 token) with the prefix KV held on the host and streamed through attention window by window can keep every prompt token in attention while the resident KV stays inside the budget. It requires the vendor attention/paging work recorded in `FEAT-llm-paged-kv-restore.md` (whole-sequence-only restore, `cell_count <= n_ctx`, SWA/recurrent-only `PARTIAL_ONLY`, head-dim/flash-attn divisibility); until that lands, `bounded_prompt_decision` refuses by name.
- **VRAM ceiling:** resident window KV <= `[models] vram_budget_bytes`; host ceiling: prefix KV <= the operator host KV budget (refusal names it when exceeded).
- **Latency budget (bounded, not measured):** per-window prefill replay cost scales with `window_tokens`; full-prompt latency is `ceil(prompt_len / window_tokens)` window passes. No perf claim is made; `TASK-llm-bench-harness.md` evidence is required before any number is published.
- **Refusal path:** `PromptFallbackDecision::Refuse` with a reason naming the exceeded bound and the unavailable technique (`crates/llm-worker/src/bounded_prompt.rs::bounded_prompt_decision`). Default `Refuse` and the landed lossy `DropOldest` contract (`TASK-llm-kv-spill-policy.md`) are unchanged; no implementation started.
- **Owner:** the FEAT-llm-paged-kv-restore implementation lane (epic-llm-expansion); implementation starts only there, after that ticket records its vendor-layer design.
- **Evidence:** `crates/llm-worker/src/bounded_prompt.rs` (decision-gate module, no fallback code); `cargo test --locked -p honkbox-llm-worker --lib bounded_prompt` 5 passed / 0 failed; scoped clippy `-p honkbox-llm-worker --lib -- -D warnings` exit 0; `cargo fmt` check exit 0. No DTO change, no server/api-types surface.
