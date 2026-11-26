# TASK: Vulkan full-FT spike via llama_opt

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** vulkan, training, llama-opt, ggml, router
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Prove or kill Vulkan-native training for the router tier. The vendored
`llama.cpp` already carries `ggml-opt` and the `llama_opt_*` API, and
`ggml-vulkan` implements the backward and AdamW/SGD ops, but nothing exercises
them from Rust. `llama_opt` trains full parameters (or a `param_filter`
subset) — not LoRA — so the artifact is a checkpoint, not an adapter.

**Context:** honkbox is Vulkan-first for inference; a Rust-native
`llm-opt-vk` trainer would remove the Python venv and ROCm from the router
tier (`.tmp/research/vulkan-training-llm-2026-11-30.md`).

**Acceptance Criteria:**

- `llama_opt_init`/`llama_opt_epoch` reachable from Rust (bindgen already
  exposes them via `llama.h:7` → `ggml-opt.h`); no new vendor patch.
- Full FT of a 350M base runs on the Vulkan backend: FunctionGemma/Gemma 3
  270M first, LFM2.5-350M second; 2K ctx, tiny dataset.
- Loss curve matches a CPU-backend reference run within tolerance on the same
  seed/dataset; `ggml_build_backward_expand` never aborts (an abort names the
  missing op — that is the LFM2 hybrid audit).
- Tokens/s and peak VRAM recorded on the 7900 XTX; checkpoint written with
  `llama_model_save_to_file` and reloaded through the worker for a smoke
  prompt.
- Gemma 4 E2B is only attempted after the 350M pass; a hang triggers the
  documented RADV workaround (`-ot 'blk\..*attn_[qk]_norm\.weight=CPU'`).
- Result decides: `llm-opt-vk` trainer profile for the router tier, or a
  written no-go that keeps ROCm as the only trainer.

**Links:** `.tmp/research/vulkan-training-llm-2026-11-30.md`;
`vendor/llama-cpp-sys-4-0.11.0/llama.cpp/include/llama.h:1714-1745`;
`src/llama-context.cpp:3800-4032`;
`ggml/src/ggml-vulkan/ggml-vulkan.cpp:15505-15874`;
llama.cpp issues #23995, #30085.


git issue: 6e577bf
