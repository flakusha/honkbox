# TASK: Downgrade in-process llama.cpp Vulkan out of default features

Status: done
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: default builds (server + llm-worker) no longer compile/link the native ggml-vulkan path; opt-in `llm-vulkan` restores it exactly; SD/whisper Vulkan defaults unchanged; default-build `backend_id` reports CPU truth; CI keeps explicit opt-in coverage.
Verification: `cargo test --locked -p honkbox-llm-worker`, `cargo test --locked -p honkbox-server --bin honkbox`, `cargo check --locked -p honkbox-server --features llm-vulkan`, clippy both feature sets, `bun run plan:index:validate`
Links: `.tmp/intercom/GPU-STABILIZATION-PLAN-2026-12-11.md`, `.tmp/intercom/FIXED-link-order-ab-2026-12-11.md`, `.tmp/intercom/FIXED-llama-default-downgrade-2026-12-11.md`, `TASK-llm-inference-feature-gating.md`, `TASK-llama-server-multi-model.md`

## Rationale

The in-process Vulkan LLM path is broken in the full server binary
(`std::bad_alloc`/crash in `load_tensors`; CPU fallback works). Shipping it
in every default build costs the ggml-vulkan shader compile on every
build/test/finalize gate for a path that cannot load. The supported Vulkan
LLM route under the new defaults is the managed external `llama-server`
(`[apps.llama_server]` in `honkbox.example.toml`) — with the honest
limitation that exactly ONE managed instance/model is supported today
(multi-model is `TASK-llama-server-multi-model.md`, design only). The
attached BYO server (`[tools] llama_server_url`) remains available for
additional models.

## Change

- `honkbox-llm-worker`: `default = []`; `llm-vulkan` stays as the opt-in
  forwarding to `llama-cpp-4/vulkan` (→ `llama-cpp-sys-4/vulkan` →
  `GGML_VULKAN=ON` in the vendored sys build script).
- `honkbox-server`: `vulkan` no longer forwards `honkbox-llm-worker/llm-vulkan`
  (SD + whisper unchanged); new opt-in server feature `llm-vulkan`;
  `release` set lists `llm-vulkan` explicitly so release binaries keep the
  pre-downgrade native build exactly.
- `backend_id` (chat + embed): `*-vulkan` labels only under
  `cfg(feature = "llm-vulkan")`; otherwise honest CPU ids
  (`llama-cpp-cpu` / `llama-cpp-embed-cpu`). `/v1/capabilities` derives from
  these ids, so no capability claims Vulkan LLM under default builds.
- CI: explicit `llm-vulkan` clippy + llm-worker test steps (Linux) so the
  opt-in path cannot silently rot; defaults elsewhere unchanged.
- `honkbox.example.toml`: single-instance limitation documented on
  `[apps.llama_server]` (comment-level only; keys verified against
  `crates/server/src/config/apps.rs`).

## Acceptance criteria

- [x] Default feature graph (server + llm-worker) has no `llama-cpp-sys-4/vulkan` (cargo tree verified in FIXED doc).
- [x] `--features llm-vulkan` still compiles the native path (check gate).
- [x] Before/after timing of the same narrow target recorded in the FIXED doc (cache state noted).
- [x] `feat/release-builds` untouched (explicit feature lists; its Linux list will need `llm-vulkan` added when it lands on post-downgrade master — flagged, not edited here).

git issue: d930637
