# TASK: GPU P0 honesty — embed CPU-fallback parity, fallback-contract test, whisper label

Status: done (2026-12-11, branch feat/sigterm-p0-2026-12-11)
Priority: P0
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: GPU-stabilization plan P0 residuals closed
(`.tmp/intercom/GPU-STABILIZATION-PLAN-2026-12-11.md` §3 P0): the embed path
gets the chat path's loud one-retry CPU fallback; a deterministic test pins
the fallback contract without a GPU; whisper stops claiming runtime Vulkan
it cannot probe.
Verification: `cargo test -p honkbox-llm-worker -p honkbox-audio-worker` +
clippy `-D warnings` on touched crates; evidence
`.tmp/intercom/FIXED-sigterm-p0-2026-12-11.md`.
Links: `.tmp/intercom/GPU-STABILIZATION-PLAN-2026-12-11.md`,
`TASK-llama-server-managed-backend.md`
Resources: no new dependency beyond workspace `tracing` in audio-worker and
tokio `signal` feature in server (same lane, SIGTERM item).

## Outcome checklist

- [x] P0.1 Embed parity (`crates/llm-worker/src/embed.rs`): on `NullResult`
  with `n_gpu_layers > 0`, exactly one retry with CPU params
  (`n_gpu_layers=0`, `main_gpu=-1`, split `None`), WARN logged, honest
  `backend_id=llama-cpp-cpu`; exact-empty `GGML_VK_VISIBLE_DEVICES=` also
  reads CPU; retry failure or non-`NullResult` failure is a loud
  `LlmError::Load` naming the attempts. No silent fallback. Log gate kept.
- [x] P0.2 Fallback-contract test (deterministic, no GPU): the loader seam
  `load_with_cpu_fallback` is driven by stub closures — NullResult→one CPU
  retry→`cpu_fallback=true`; retry failure→loud error; other errors and
  already-CPU loads never retry. Removing the retry branch fails
  `nullresult_retries_once_on_cpu` (call sequence `[false, true]` pinned).
- [x] P0.3 Whisper honesty (`crates/audio-worker/src/stt.rs`): runtime
  device probe is unavailable in this stack — `whisper_rs::vulkan::
  list_devices()` references `ggml_backend_vk_*` symbols the vendored
  whisper-rs-sys 0.15 native lib does not export (link-verified undefined
  symbols), and the context exposes no device info. Advertisement is now
  compiled-feature truth stated as such: `whisper-vulkan-compiled` when
  built with `stt-vulkan` and Vulkan is not env-hidden, else
  `whisper-cpu`; a WARN at load says the probe is unavailable and the
  label is not a Vulkan-use claim. No real-model STT claim is made.
