# FEAT: Rust trainer — `honkbox train` via llama_opt

**Status:** Not Started
**Priority:** medium
**Effort:** Large
**Epic:** epic-llm-training
**Tags:** llm, training, rust, llama-opt, vulkan, router, subcommand
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Productize the Vulkan full-FT path as a Rust trainer inside honkbox: a
`honkbox train` subcommand of the existing binary, launched as a supervised
child by the train route, using the vendored `llama.cpp` optimizer
(`llama_opt_init`/`llama_opt_epoch`) through `llama-cpp-4`. No Python venv, no
ROCm, no adapter merge; the artifact is a full GGUF checkpoint.

**Context:** `llama-cpp-4 0.11` already wraps `opt_init`/`opt_epoch`/
`opt_param_filter_all` and `LlamaModel::save_to_file`, but the raw model/context
handles are not reachable, so the functions are dead code; dataset and result
C APIs are unwrapped. Research: `.tmp/research/honkbox-rust-training-2026-11-30.md`.

**Acceptance Criteria:**

- `vendor_patches/` gains one `llama-cpp-4` patch (manifest entry +
  `[patch.crates-io]`): `LlamaModel::raw()`, `LlamaContext::raw()`, RAII
  `Dataset`/`OptResult`, and a safe `train` module; `bun scripts/vendor-patches.ts
  sync` reproduces it from a clean `vendor/`.
- `honkbox train --job job.json` runs standalone: loads the base GGUF, builds
  the dataset, runs epochs, writes `metrics.jsonl` per epoch, `train.json`, and
  the checkpoint; exit code and stderr are the only failure channel.
- SFT dataset prep is pure and unit-tested without a model: chat template +
  tokenize, pad/truncate to `n_ctx`, labels = next-token ids, `n_ctx % n_batch
  == 0` enforced before the child starts.
- Trainer honours `supervisor::Spec`: cancel kills the process group; the last
  completed epoch's checkpoint and metrics survive; the GPU lease is held for
  the child's lifetime and released on reap.
- Bundle records base/dataset/checkpoint sha256, hyperparams, backend id and
  device name; `/v1/train` reports stage `training` and terminal `succeeded`
  with the checkpoint path.
- Tests: dataset prep unit tests; a graph smoke test behind
  `HONKBOX_TRAIN_SMOKE_MODEL` (tiny GGUF) asserting loss decreases on 8 rows;
  contract test for `job.json` parse/validation errors.

**Change:**

- `crates/llm-train/` (new): `ffi.rs` (the only `unsafe` module,
  crate-local `unsafe_code = "allow"` per `crates/ash-backend/Cargo.toml:13-21`),
  `dataset.rs`, `run.rs`, `manifest.rs`.
- `crates/server/src/main.rs`: `Command::Train(TrainArgs)` wired to
  `honkbox_llm_train::run`; `routes/train.rs` passes `current_exe()` + args.
- `vendor_patches/3000-llama-cpp-4-opt-training.patch` + `vendor.manifest.toml`.
- `crates/api-types`: train status gains `trainer: "llm-opt-vk"` and
  `checkpoint` artifact.

**Out of scope:** LoRA/QLoRA, loss masking (`TASK-train-loss-mask`), gradient
checkpointing, multi-GPU, adapter hot-swap, dataset export.

**Links:** `.tmp/research/honkbox-rust-training-2026-11-30.md`;
`.tmp/research/vulkan-training-llm-2026-11-30.md`; depends on
`TASK-vulkan-llama-opt-spike` (issue 6e577bf) and reuses the
`FEAT-llm-train-route` (issue 35735df) child seam.


git issue: 9294231
