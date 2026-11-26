# TASK: Completion-only loss masking for llama_opt

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** llm, training, ggml, vulkan, loss-mask, sft
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

`llama_opt` trains on every position: labels are one-hot rows
(`llama-context.cpp:3968-3981`) and the cross-entropy backward is
`(softmax − y)·grad/nr` (`ggml-cpu/ops.cpp:12148-12150`), so a zero label row
still produces gradient. Tool-call SFT therefore spends most of the loss
signal reconstructing the system prompt and tool schemas. Add per-position
masking so only completion tokens train.

**Context:** `.tmp/research/honkbox-rust-training-2026-11-30.md` §4.

**Acceptance Criteria:**

- A negative `labels_sparse` sentinel in `llama-context.cpp` marks a position
  as masked; masked rows contribute zero loss **and** zero gradient.
- Implemented for the CPU backend and the Vulkan backend
  (`CROSS_ENTROPY_LOSS`/`CROSS_ENTROPY_LOSS_BACK` already exist in
  `ggml-vulkan.cpp:8782-9344`); a kernel unit test asserts loss and grad are
  exactly zero on masked rows and unchanged on unmasked rows.
- Trainer dataset prep emits the sentinel for prompt tokens; a pure unit test
  covers a tool-call example (system + schema + user + completion).
- A/B smoke on the router base: masked run beats unmasked on the tool-call
  smoke eval's call-format accuracy at equal steps; both runs recorded in the
  ticket.
- Patch lands as a `vendor_patches/` entry with an upstream PR link; if
  upstream rejects it, the patch stays local and `vendor.manifest.toml`
  documents why.

**Change:**

- `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/src/llama-context.cpp` (sentinel).
- `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (mask
  multiply in forward and back), shaders under `ggml/src/ggml-vulkan/vulkan-shaders/`.
- `crates/llm-train/src/dataset.rs` (emit sentinel), tests.

**Out of scope:** LoRA, sample weighting, sequence packing.

**Links:** `.tmp/research/honkbox-rust-training-2026-11-30.md` §4;
`FEAT-rust-trainer-llama-opt`.


git issue: 185c450
