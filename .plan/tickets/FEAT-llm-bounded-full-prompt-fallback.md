# FEAT: Bounded full-prompt fallback (CPU replay / chunked-prefix attention)

Status: proposed
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a decision gate first records whether bounded CPU full-context replay or chunked-prefix attention preserves full-prompt semantics inside `[models] vram_budget_bytes`; no prompt token is silently dropped, and implementation starts only after the gate records the chosen technique, VRAM ceiling and latency budget.
Verification: decision record only at this stage; implementation-time tests are stub-backed (`cargo test --locked -p honkbox-llm-worker --lib`), no GPU/model required for the decision.
Links: `.tmp/intercom/REVIEW-llamacpp-vulkan-perf-2026-12-03.md` (BLOCKER-SPILL-RESTORE resolution), `FEAT-llm-paged-kv-restore.md`, `TASK-llm-kv-spill-policy.md`, `TASK-llm-bench-harness.md`, `FEAT-ash-llm-host-kv-attention-streaming.md`, `.tmp/research/llm-runtime-memory-2026-11-25.md`
Resources: existing review/research docs and harness design; no GPU, model download or implementation at ticket stage

## Decision gate

`DropOldest` respects the VRAM budget by permanently dropping the oldest prompt tokens; the review confirms the wrapper has no generic prefix-restore path (`vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`, `llama-kv-cache.cpp:2521-2526,2239-2241`). Before any code, record one of these choices and its measured or bounded costs:

- **Bounded CPU full-context replay:** use the whole-prompt state path (`llama.h:889-903`, `llama-context.cpp:3973-4025`) with a host/CPU-sized context and replay into the request context. Keeps full-prompt attention without a vendor attention rewrite, but host memory scales with prompt length × KV bytes/token, full prefill replay adds latency, and transfers must stay inside `[models] vram_budget_bytes`. Prove the bound before choosing.
- **Chunked-prefix attention:** keep bounded resident KV windows and stream attention over host-held prefix KV (precedent: `FEAT-ash-llm-host-kv-attention-streaming.md`, `TASK-llm-prefix-kv-reuse.md`). Smaller resident KV, but requires vendor attention/paging work, pays per-window bandwidth/latency, and still must satisfy the head-dim/flash-attn divisibility constraints recorded in `FEAT-llm-paged-kv-restore.md`.

The gate must name the VRAM ceiling, latency budget, refusal path when the bound cannot be met, and an owner. Default `Refuse` and the landed `DropOldest` contract stay unchanged until the gate passes. No implementation, no silent truncation, and no perf claim without `TASK-llm-bench-harness.md` evidence.
