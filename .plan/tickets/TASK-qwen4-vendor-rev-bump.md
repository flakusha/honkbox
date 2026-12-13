# TASK: Vendor llama.cpp rev bump to ≥ 74e7f44 (v1.1.1)

Status: in-progress (bump to 74e7f44 landed on master; box 4 KLD-vs-0.12.0-baseline + GPU smoke deferred; further bump to d3178706 HELD — Vulkan SIGSEGV, verdicts 90a9148b/713d3f99/47f58486)
Priority: P0
Epic: epic-qwen4-support
Owner: vendor-ledger owner (operator-confirmed 2026-12-11)
Acceptance: `vendor.manifest.toml` pins an upstream llama.cpp git rev ≥ `74e7f44` (v1.1.1, PR #33626) instead of the crates.io `llama-cpp-sys-4` 0.12.0 tarball; the vendor patch stack regenerates and converges (`0000` C-ABI patch first, `1000` mtmd vendor-hash link patch re-verified, `2000` whisper localizations unaffected); the workspace builds Vulkan and existing LLM smoke passes with a Qwen3.5 GGUF unchanged.
Verification: `bun scripts/vendor-patches.ts sync --dry-run`, `cargo build --locked -p honkbox-server`, `bun run test:server`, `cargo test --locked -p honkbox-llm-worker`, one lavapipe smoke build
Links: `.tmp/research/qwen4-support-2026-12-05.md` §3 (crate bump is NOT the path) + §6 item 1; https://github.com/ggml-org/llama.cpp/pull/33626 (merged 2026-12-03 18:18:55Z as `74e7f44`); v1.1.1 via https://newreleases.io/project/github/ggml-org/llama.cpp/release/v1.1.1; `vendor.manifest.toml:60-74`; prior bump process `TASK-vendor-llama-cpp-sys-bump-0.12.0.md`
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

Update 2026-12-11 (llama-submodule-bump lane; branch `feat/llama-submodule-bump-2026-12-11`, NOT committed/landed): submodule bump attempted `74e7f44650e264c311e777cd894e24f9847dc050` -> `d3178706c44cca43ac5f4c37b60715f9aa254938` (upstream HEAD via `git ls-remote`, 2026-12-11). Patch revalidation: 1000 KEEP-AS-IS (mtmd still PRIVATE `vendor::hash`, tools/mtmd/CMakeLists.txt:129, install mtmd only :162); 1200 REFRESHED (`SOURCE_REV` 1c2adc75f6 -> d3178706c4); 1300 REFRESHED (`common_chat_prompt_part::is_input` field -> `is_input()` method, chat.h:309-315; tool_choice/parse signatures unchanged); 1100/1310/1320/1330 KEEP-AS-IS (moe_cache_cpu_share llama.h:410, split_mode :201/:339 present; decision_order still zero hits; quantize_params tail identical, 9 fields llama.h:469-477). Build: llm-worker + server EXIT 0 on new rev; vendor sync converged. Vulkan repro verdict: NOT FIXED — worse: every Vulkan load (stories260K logits default + `--n-gpu-layers 99`, Qwen4-35B chat `--n-gpu-layers 8`, LFM2.5-VL-1.6B chat) now SIGSEGV/SIGABRT inside `load_tensors` (`load_tensors: loading model tensors...` then die; `GGML_VK_VISIBLE_DEVICES=1` prints `double free or corruption (out)`) instead of the @74e7f44 `std::bad_alloc` -> loud CPU fallback (EXIT 0). CPU control stories260K EXIT 0. Upstream `llama-completion` built from the same HEAD tree loads+runs Vulkan EXIT 0 standalone, so the crash is honkbox-binary-side. Refined by discriminator runs: a llama-only build (`--no-default-features --features llm-vision,honkbox-llm-worker/llm-vulkan`, 1x `ggml_backend_vk_init` vs 3x default) STILL heap-corrupts — lldb backtrace: `llama_backend_init` enumeration succeeds (2 devices printed), then abort `malloc(): invalid size (unsorted)` in `gguf_init_from_file` -> std::string/unordered_map alloc (frames: gguf_init_from_reader -> operator new -> libc abort), i.e. corruption already done during backend enumeration, first detected at next malloc. The llama-only binary still carries 2x `ggml_backend_load_all` (llama + whisper CPU ggml via audio-worker). [INFERENCE: ggml backend-registry/device-props ABI drift between llama@HEAD and the whisper CPU copy, interposed at `ggml_backend_load_all`; fix = localize llama ggml archives in sys build.rs (precedent sd 0007/2000 whisper), a new large patch, not a minimal adaptation.] Bisect recommendation if pursued: pin submodule to the newest rev where the multi-copy honkbox binary still loads Vulkan (walk back from HEAD toward 74e7f44), or land the localize patch first and retest HEAD. Per stop-rule nothing was committed; worktree preserved uncommitted for director decision. Box 4 (vs-0.12.0-baseline KLD) STILL unchecked — no 0.12.0 baseline exists here.

Update 2026-12-11 (localize-first lane, director decision ii): baseline committed (`37de86ea5` pin, `99838d172` patch refreshes), then new sys patch `1400-llama-cpp-sys-4-localize-llama-ggml.patch` implemented mirroring 0007/2000 inverted: folds llama/ggml/ggml-base/ggml-cpu/ggml-vulkan/mtmd archives via `ld -r --whole-archive`, localizes 7436 non-FFI strong globals keeping bindings `pub fn` surface (incl. ggml_*/gguf_*) + llama_*/mtmd_* + every undefined symbol of non-folded archives (llama-common/ggml-rpc/tools impls; cycle-1 link failed on `ggml_log_internal` from rpc transport.cpp, fixed by the external keep-set), W/V/u globals kept. Committed `f0d34d5e1`. Verdict: LOCALIZE DOES NOT FIX — repro matrix identical (stories260K Vulkan EXIT 139 in load_tensors, Qwen4 chat ngl8 EXIT 139, LFM-VL chat EXIT 139, CPU control EXIT 0); nm confirms localization applied and the pre-1400 binary already had ZERO duplicate global symbols, refuting the interposition theory. Root cause is NOT cross-copy symbol interposition; remaining suspects: static-initializer/ctor side effects from other vendored objects in the multi-copy binary, or an upstream ggml-backend load-path change between 74e7f44 and HEAD that only manifests under honkbox link composition. Bisect candidates (GitHub API, 3 calls): prime `759d43c1ea14b12bcc18b1dc4405da3a8d46ed69` (2026-12-09, ggml/src/ggml-backend.cpp: separate host weight copy per split #33256); boundary `a89559540d6dec7ac9d01e3bddd0e0a004dec1c9` (2026-12-03, view-init-after-buft-split #25584) / `74e7f44` (bad_alloc, no crash); known GOOD `1c2adc75f`, known BAD `d3178706`. src/llama-model-loader.cpp untouched since 2026-12-02 in-window. Guide row/count NOT updated (1400 ineffective; do not advertise as landed fix). notice:check EXIT 1 deterministic on this branch (+1 duplicate llama-cpp-sys-4 MIT line; dev/master EXIT 0) — bump-induced cargo-about double-count, plausibly the new `licenses/` subtree in llama.cpp@HEAD walked as part of the sys crate dir; generator fix out of scope, NOTICE left unmodified. Box 4 STILL unchecked.

Update 2026-12-11 (bisect GO lane; branch `feat/llama-submodule-bump-2026-12-11`, NOT finalized): Phase A — temporary llm-worker-only example probe at HEAD+1400 loads stories260K CLEAN on Vulkan (`PROBE_LOADED_OK`, 6/6 layers Vulkan1, no fallback; example deleted after) → server composition is the culprit, not llm-worker or the pin per se. Minimal-feature server crashes (134) at every pin — vehicle abandoned. Phase B — full-server pin bisect (1400 disabled, stories260K Vulkan, `HONKBOX_LLAMA_LOG=1`): `a89559540d` (2026-12-03) BAD_ALLOC→CPU-fallback EXIT 0; `759d43c1ea` (2026-12-09) BAD_ALLOC→CPU-fallback EXIT 0 (identical `std::bad_alloc` + fallback WARN); `74e7f44650` control BAD_ALLOC (dev oracle, known baseline); HEAD `d3178706c4` CRASH 139. Example-probe control at 74e7f44 loads CLEAN on Vulkan — bad_alloc is composition-dependent at every Dec pin. NO CLEAN pin found → no pin committed (stop rule); worktree restored to committed HEAD+1400 state (`37de86ea5`/`99838d172`/`f0d34d5e1`/`b42bc09bb`), probe edits reverted, vendor resynced converged. Probe-only patch tweaks recorded (1300 `is_input` field at `a8955954` → method at `759d43c1`+HEAD; per-pin `SOURCE_REV`). Phase C — dev-master oracle rebuilt into shared target, stories Vulkan EXIT 0 via CPU fallback (known-good restored). Window: graceful BAD_ALLOC spans 74e7f44 (Dec 2) → 759d43c1 (Dec 9), escalating to heap-corruption crash at HEAD; `1c2adc75f` (Nov) GOOD point unprobed this turn. Box 4 vs-the-0.12.0-baseline STILL unchecked — no 0.12.0 baseline exists in this environment. Evidence: `.tmp/intercom/FIXED-llama-submodule-bump-2026-12-11.md` (bisect section), worktree `.tmp/phaseB-full-*.log`, `.tmp/phaseC-oracle.log`.

Update 2026-12-11 (composition probe lane; branch `feat/llama-submodule-bump-2026-12-11`, NOT finalized): static census — server unconditionally links three ggml stacks (`llama-cpp-sys-4` via llm-worker, `diffusion-rs-sys` via sd-core, `whisper-rs-sys` via audio-worker); `honkbox-ash-backend` optional/absent from default tree. Probe crate (worktree `.tmp/probe-crate/`, uncommitted): stage 0 llama-only CLEAN; stage 2 sd+whisper linked+exercised CLEAN (first sd touch devirtualized — 0 `sd_*` symbols, discarded; real cancelled-`generate` touch: 17 `sd_*` symbols); stage 3 + vision/moe-cache feature parity CLEAN — all EXIT 0, `offloaded 6/6`, no `bad_alloc`. Verdict: INTERACTION (link order / server-only crates / server init), no single culprit archive; 1400-localize of llama ggml insufficient because probe needs no localize at all. Next discriminators: nm/init_array diff vs rebuilt HEAD server; link-order A/B. Evidence: `.tmp/intercom/FIXED-llama-submodule-bump-2026-12-11.md` (composition section), worktree `.tmp/probe-stage*.log`, `.tmp/cargo-tree-server.txt`. Box 4 STILL unchecked.
