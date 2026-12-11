# TASK: Vendor llama.cpp rev bump to ≥ 74e7f44 (v1.1.1)

Status: in-progress (bump landed; KLD/GPU smoke deferred - see Outcome)
Priority: P0
Epic: epic-qwen4-support
Owner: vendor-ledger owner (operator-confirmed 2026-12-11)
Acceptance: `vendor.manifest.toml` pins an upstream llama.cpp git rev ≥ `74e7f44` (v1.1.1, PR #33626) instead of the crates.io `llama-cpp-sys-4` 0.12.0 tarball; the vendor patch stack regenerates and converges (`0000` C-ABI patch first, `1000` mtmd vendor-hash link patch re-verified, `2000` whisper localizations unaffected); the workspace builds Vulkan and existing LLM smoke passes with a Qwen3.5 GGUF unchanged.
Verification: `bun scripts/vendor-patches.ts sync --dry-run`, `cargo build --locked -p honkbox-server`, `bun run test:server`, `cargo test --locked -p honkbox-llm-worker`, one lavapipe smoke build
Links: `.tmp/research/qwen4-support-2026-12-05.md` §3 (crate bump is NOT the path) + §6 item 1; https://github.com/ggml-org/llama.cpp/pull/33626 (merged 2026-12-03 18:18:55Z as `74e7f44`); v1.1.1 via https://newreleases.io/project/github/ggml-org/llama.cpp/release/v1.1.1; `vendor.manifest.toml:41-62`; prior bump process `TASK-vendor-llama-cpp-sys-bump-0.12.0.md`
Resources: `vendor/` re-sync (`rm -rf vendor/` + sync); GLSL build cost discipline per `AGENTS.md` glslc slot limiter; crates.io `llama-cpp-sys-4` 0.12.0 confirmed latest (API check 2026-12-05), so the rev move is mandatory, not optional
## Pre-bump record (checklist step 1, operator-confirmed 2026-12-11)

- Owner: vendor-ledger owner. Approver: operator. Trigger: family-watch tickets or a blocking arch gap (this ticket's case-40 gap is the trigger).
- Old-pin baseline: `bun scripts/vendor-patches.ts sync` converged 19/19 on 2026-12-11; patch ledger blob SHAs recorded in `.tmp/intercom/FIXED-qwen4-bump-prep-2026-12-11.md` (gitignored scratch, not committed).

## Change

- Move the `llama-cpp-sys-4` source in `vendor.manifest.toml` from the
  crates.io 0.12.0 pin (llama.cpp `1c2adc75f` / b12388) to an upstream git
  fetch pin (`github.com/ggml-org/llama.cpp`, full-SHA rev ≥ `74e7f44`);
  deliberate `Cargo.lock` update preserving the `--locked` contract.
- Regenerate the vendor patch stack against the new tree: `0000` C-ABI patch
  first; re-verify the `1000` mtmd vendor-hash link patch still applies
  (research §3); confirm `2000`/`2100` whisper localizations and the
  multi-ggml COMDAT patches land unchanged or are regenerated.
- The delta we are buying (PR #33626): `case 40: LLM_TYPE_35B_A3B` in
  `load_arch_hparams`, dense `ffn_gate/up/down` accepted when `n_expert == 0`
  (the vendored 0.12.0 `src/models/qwen4exp.cpp:168-171` only accepts
  `case 48`, so Qwen4 GGUFs fail with `LLM_TYPE_UNKNOWN` today), division by
  `max(n_expert_used, 1)`, chat-template jinja + 248320-vocab wiring,
  server/parser tweaks. **Support extends arch `qwen4exp`; upstream has no
  `LLM_ARCH_QWEN4*`** (`src/llama-arch.h` fetched raw 2026-12-05) — the rev
  bump is the whole fix.
- Keep `LLAMA_OPENSSL = "OFF"` and `LLAMA_NO_SCCACHE = "1"` settings from the
  0.12.0 bump working on the git checkout (build-script table + `[env]`).
- Licensing note: llama.cpp stays MIT; model weights remain the operator's
  responsibility — honkbox records digest/source only.
- Deferred (NOT in this bump): exposing the new upstream GGUF-quant knobs as
  wrapper builder options (target_bpw/target_size target-driven
  quantization, stats state_file, target_exclude, abort callback). The
  1320 patch fills the 9 new llama_model_quantize_params fields with
  inactive values (nulls, target_bpw: -1.0, target_size: -1, the upstream
  unset sentinels); wiring them up is a follow-up.

## Acceptance criteria

- [x] `vendor.manifest.toml` pins a full-SHA git rev ≥ `74e7f44`; `bun scripts/vendor-patches.ts sync` converges and `--dry-run` reports the tree converged.
- [x] Regenerated patch stack: every patch applies with provenance header; `1000` mtmd vendor-hash link patch re-verified against the new tree (or retired with evidence it is no longer needed).
- [x] `cargo build --locked -p honkbox-server` links (Vulkan) and `--no-default-features` CPU check passes.
- [ ] Existing LLM smoke unchanged: a Qwen3.5 GGUF still loads and produces self-KLD-0 logits vs the 0.12.0 build on the same inputs.
- [x] `vendor/.../src/models/qwen4exp.cpp` in the synced git tree accepts `case 40` and the dense-FFN branch.

## Outcome (finalizer lane, 2026-12-11; rebased onto master 74600b7a)

Landed post-rebase gates (all with CARGO_TARGET_DIR=/tmp/cargo-honkbox):
vendor sync EXIT 0 plus --dry-run converged 23/23 (0010 applied on top of the bump);
default-link gate EXIT 0 (141 test binaries, no duplicate symbols, cold build);
codegen:check EXIT 0 (api-types 54 pass, openapi 90 routes);
notice:check/deny/spdx EXIT 0; cargo test -p honkbox-llm-worker EXIT 0 (67 pass/1 ignored);
clippy -p honkbox-llm-worker -D warnings EXIT 0; CPU check
(--no-default-features -p honkbox-server) EXIT 0.
Patch-ledger guide counts corrected to 23 (12 diffusion-rs incl. master 0010).

DEFERRED (box 4 stays unchecked, Status stays in-progress): Qwen3.5 self-KLD-0 smoke
(bench:llm:kld) and Qwen4 GPU load smoke - no GGUF weights available in this
environment (no models/ tree). The KLD-pending note in patch 1300 stays until that run.

Update 2026-12-11 (chat-token-fix lane): (a) Qwen4-35B-A3B case-40 load+logits+chat PROVEN via the landed loud CPU fallback (Vulkan upstream `std::bad_alloc` in `load_tensors` @74e7f44 still open; `backend_id: llama-cpp-cpu`); (b) chat `UnknownTokenType` (CONTROL-token detokenize) fixed in `a6b894700` — Qwen4 chat EXIT 0 with literal `<think>` piece; (c) self-KLD-0 same-build PASS (Qwen3.5-9B dumps byte-identical, KLD 0.000000 via `scripts/llm-bench/kld.ts`) — box 4 vs-the-0.12.0-baseline as written remains unchecked (no 0.12.0 baseline binary/dump in this environment); (d) `n_gpu_layers` knob exposed in `cfa21e979` (CLI `--n-gpu-layers` + `cache.n_gpu_layers` config; absent = all-layers default unchanged; `0` still pays the Vulkan attempt and fails loudly at this rev). GPU load smoke remains deferred pending the upstream Vulkan fix.
