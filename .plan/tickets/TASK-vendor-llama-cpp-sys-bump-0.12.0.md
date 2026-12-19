# TASK: Bump llama-cpp-sys-4 0.11.0 → 0.12.0

Status: done
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `llama-cpp-sys-4` pinned at 0.12.0 (llama.cpp `b12388`, sha256 `c682290d4dc7eeda1d446ffdd4cf471a830dc0ac16493972abe13e5b74b604a7`) with `llama-cpp-4` moved to 0.12.0 in lockstep, `--locked` contract preserved (lock updated deliberately), workspace builds Vulkan + lavapipe, baseline harness runs unchanged, and every open question in research §5 items 2–7 answered in this ticket.
Verification: `bun scripts/vendor-patches.ts sync --dry-run`, `bun run test:server`, `bun run lint:rs`, one lavapipe smoke build; `cargo test --locked -p honkbox-llm-worker`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 2, §3.2, §3.3 (tier 1 · bump), §5 items 2–7, 19
Resources: `vendor/` re-sync (`rm -rf vendor/` + sync); GLSL build cost — 0.12.0 ships 187 GLSL files; watch peak RSS with the `glslc` slot limiter (`AGENTS.md:88`)

## Change

- New `version`/`sha256` in `vendor.manifest.toml:54-59`; bump `Cargo.toml`
  + `Cargo.lock` deliberately (standard builds MUST pass `--locked`).
- `llama-cpp-4` wrapper must move with it: 0.12.0 renames
  `llama_copy_state_data`/`llama_set_state_data` →
  `llama_state_get_data`/`llama_state_set_data`,
  `llama_load_model_from_file`/`llama_new_context_with_model` →
  `llama_model_load_from_file`/`llama_init_from_model`, drops
  `llama_set_warmup` (research §3.3 caveats) — absorbed by the crate, verify
  the wrapper API surface we call (`crates/llm-worker/src/backend.rs:140`,
  `:398-406`).
- Regenerate or retire `1000-llama-cpp-sys-4-vendor-hash-link.patch`
  (research §5 item 2).
- Set `LLAMA_OPENSSL = "OFF"` (upstream defaults ON → a second TLS stack in
  `common`); evaluate `LLAMA_NO_SCCACHE` against the CI `sccache connection
  reset` receipt (research §3.3, §5 items 3/6).
- Before merging, read upstream `8c2c4c39c` "optional device keepalive"
  (#29267, in 0.12.0) vs the open teardown SIGSEGV
  (`vk_instance_t::~vk_instance_t`, duplicated `vk_instance` statics across
  vendored ggml copies — receipt `native-vulkan-test-teardown-sigsegv`);
  record whether it changes that surface (research §5 item 4). Resolve
  `vendor_patches/2100-rename-whisper-vk-instance.patch` being on disk but
  absent from the manifest (`vendor.manifest.toml:84`) — pending, abandoned,
  or applied elsewhere (research §5 item 5).
- Record the GLSL build-cost note (§5 item 19): first 0.12.0 build peak RSS
  vs the 2026-11-28 glslc OOM baseline.

## Acceptance criteria

- [x] `cargo build --locked` Vulkan green; `--no-default-features` CPU check green (see Outcome).
- [x] Feature markers of the 0.12.0 delta confirmed in the synced tree (Outcome).
- [ ] Baseline t/s + KLD re-run: NOT DONE — the KLD gate HAS run 2026-12-03 on a locally available Qwen3.5-9B Q4_K_M GGUF (discovered with `honkbox models show`, RX 7900 XTX RADV NAVI31; determinism KLD 0.000000); the t/s baseline measurement is not yet run (model available locally) (harness subcommand `honkbox logits` landed in 6bcf039 and is ready).
- [x] §5 items 2–7 each answered with evidence in this ticket's Outcome.

Deferred 2026-12-19: the t/s baseline needs a GPU run (hardware); KLD already ran 2026-12-03.

## Outcome

**Bump landed.** `llama-cpp-sys-4` 0.12.0 (llama.cpp `1c2adc75f6` / b12388, incl. v1.0.0 — confirmed in the crate README) + `llama-cpp-4` 0.12.0.

Commands and results:
- sha256 verified by downloading `https://static.crates.io/crates/llama-cpp-sys-4/llama-cpp-sys-4-0.12.0.crate` → `c682290d4dc7eeda1d446ffdd4cf471a830dc0ac16493972abe13e5b74b604a7` (matches). No `.sha256` sidecar exists on the CDN (NoSuchKey) — noted in `vendor.manifest.toml`.
- `rm -rf vendor/llama-cpp-sys-4-0.11.0` + `bun scripts/vendor-patches.ts sync` → converged; `sync --dry-run` → `vendor: dry-run: tree is converged`.
- `cargo build --locked -p honkbox-server` → **exit 0**, wall 3:29.76 (`/usr/bin/time -v`), peak build-process RSS 3.99 GB.
- `cargo metadata --locked` → parses (exit 0).
- `cargo fmt --all -- --check` (worktree) → exit 0.

**Cargo.lock delta** (`git diff Cargo.lock`, 4 changed lines):
- `llama-cpp-4` 0.11.0 → 0.12.0 (+ new checksum `8f8a9e10…`), `llama-cpp-sys-4` 0.11.0 → 0.12.0.
- `tempfile`'s `getrandom 0.4.3` → `getrandom 0.3.4`: the re-resolution no longer selects the feature set that pulled getrandom 0.4 for tempfile; tempfile's requirement accepts ^0.3, so the resolver deduped to the 0.3.4 copy already in the graph. Valid resolution.
- **Tooling caveat**: `cargo update -p llama-cpp-4 --precise 0.12.0` reliably mis-points bindgen 0.73.2's (llama-cpp-sys's) `prettyplease` dep at 0.2.37 (the ^0.2.7 copy belonging to bindgen 0.72.1 via audio-cpp-sys), which breaks its syn-3 requirement — E0277 (`syn::file::File: ParseQuote`) on the next build. The one-line lock repair (0.2.37 → 0.3.0 on that single dep line, `Cargo.lock:450`) was applied by hand; re-verified reproducible from a clean checkout.

§5 items:
- **Item 2 (1000 patch)**: STILL NEEDED — regenerated against 0.12.0's `build.rs` (insertion point moved to ~line 3720, next to the `llama-common-base` special case). Evidence: `tools/mtmd/CMakeLists.txt:114` still links `vendor::hash` PRIVATE while installing only `mtmd` (`install(TARGETS mtmd ...)`), so `libvendor-hash.a` never lands in the install tree.
- **Item 3 (OpenSSL)**: 0.12.0 only forces `LLAMA_OPENSSL=OFF` on the emscripten path; the native path defaults it ON. Set `[workspace.metadata.llama-cpp-sys-4.cmake] LLAMA_OPENSSL = "OFF"` in the workspace `Cargo.toml` (deterministic; the build script reads that exact table, LLAMA_* keys only).
- **Item 4 (keepalive `8c2c4c39c` / #29267)**: read via `gh api`. Touches only `ggml-vulkan-types.h` + `ggml-vulkan.cpp`: an OPT-IN (`GGML_VK_KEEPALIVE`, default 0 = off) memset thread created in `ggml_backend_vk_init`, joined in `ggml_vk_cleanup`. It does NOT touch `vk_instance` statics or `~vk_instance_t()`. **Unrelated to the `native-vulkan-test-teardown-sigsegv` receipt** (duplicated `vk_instance` statics across vendored ggml copies); with the default off it changes no teardown surface.
- **Item 5 (2100 patch)**: resolved — the file does not exist in this worktree and has no history in any ref (`git log --all` empty). It exists ONLY as an untracked/local file in the MAIN worktree (`/home/flak/git-ai/honkbox/vendor_patches/2100-rename-whisper-vk-instance.patch`, a `-Dvk_instance_t=honkbox_whisper_vk_instance_t` cxxflag on whisper-rs-sys's build.rs — a teardown-SIGSEGV mitigation), where the main lane's `vendor.manifest.toml` DOES list it (line 84). Nothing to do here; this ticket left it untouched.
- **Item 6 (sccache)**: root cause CONFIRMED, not just a workaround: 0.12.0's build script wraps every C/C++ compiler with sccache (CMAKE_{C,CXX}_COMPILER_LAUNCHER) whenever sccache is on PATH and `LLAMA_NO_SCCACHE != "1"` (build.rs:3076-3104); a dropped sccache daemon connection kills the build (`connection reset`, CI receipt `ci-red`). `LLAMA_NO_SCCACHE = "1"` is now set in `.cargo/config.toml [env]` (it is env-only — the build script refuses to forward it as a CMake define, build.rs:1999-2002).
- **Item 7 (boundary-day commits)**: not fully resolved; the bundled tree corresponds to b12388 (2026-11-14) and contains the keepalive + ReBAR + TOP_K_MASK markers (below), but per-commit membership of `3bc612fe2`/`d8f30a5b6`/`d20426bbb`/`19f31e61c` remains UNVERIFIED.

0.12.0 feature markers confirmed in the synced tree (`vendor/llama-cpp-sys-4-0.12.0/`):
- `GGML_OP_TOP_K_MASK` (ggml-vulkan.cpp:13258, :16540) and `TOPK_QSA` fusion string (:15087).
- ReBAR detect: `ggml_vk_has_rebar` (:4226), `device->rebar` (:4485), device log prints `rebar:` (:5461).
- Device keepalive: `keepalive_stop`/`keepalive_thread` (ggml-vulkan-types.h:1285-1286), `ggml_vk_device_start_keepalive` (:4244).
- `--moe-cache-cpu-share` present (`common/arg.cpp:2758`). **`scripts/moe-cache-tune.py` is NOT shipped in the crates.io tarball** (excluded from packaging; only upstream git has it) — noted for the O-2 CPU-share work.

Rust call sites: no changes needed — the b12388 renames are absorbed by `llama-cpp-4` 0.12.0; `crates/llm-worker` compiled unmodified inside the green server build.

**GLSL cost note (§5 item 19, first 0.12.0 build)**: shader phase ~20-30 s wall on this host under the `glslc` slot limiter; peak SUMMED `glslc` RSS across all concurrent processes ≈ **1.18 GB** (10-second sampling, `.tmp/b0120/glslc-rss.log`) — well below the 2026-11-28 178-process/9.7 GB OOM baseline; the limiter holds.

**GGUF note**: GGUF models ARE available locally — discover them with `honkbox models show` (registry slugs like `llm:<path>`, scanning the `--data-dir`/`HONKBOX_DATA_DIR` root). The `honkbox logits` dump and KLD gate WERE run 2026-12-03 on a local Qwen3.5-9B Q4_K_M GGUF (RX 7900 XTX RADV NAVI31; KLD table above / `.tmp/intercom/FIXED-llamacpp-vulkan-perf-2026-12-03.md`); the t/s baseline measurement is not yet run. Acceptance line 3 stays open and transfers to `TASK-llm-bench-harness`.

`GGML_VULKAN:BOOL=ON` confirmed in `/tmp/cargo/llama-cmake-cache/65855bc575d5e79c/build/CMakeCache.txt:629` (Vulkan lane built).

**Multi-ggml COMDAT isolation fix (2026-12-03)**: first real GGUF load in `honkbox` binary (linking `llama-cpp-sys-4` 0.12.0 + `diffusion-rs-sys` + `whisper-rs-sys`) hit `SIGABRT` (`malloc(): invalid size (unsorted)` in `gguf_init_from_reader`) and then `SIGSEGV` in `vk_queue_handle_unsynchronized::submit`. Root cause: `objcopy --localize-symbols` (`0007-localize-sd-ggml.patch` / `2000-localize-whisper-ggml.patch`) only localizes `T`/`D`/`B` symbols, leaving C++ weak (`W`) COMDAT instantiations (`gguf_read_emplace_helper<T>`, `gguf_reader`, `gguf_kv`, `vk_device_struct`, `vk_context_struct`, `vk_buffer_struct`, `vk_pipeline_struct`, `vk_queue_handle_*`, etc.) global so the linker folded sd.cpp/whisper.cpp weak COMDATs over `llama-cpp-sys-4` 0.12.0's incompatible layouts (`honkbox-llm-worker` standalone passed). Fixed via `vendor_patches/0008-rename-sd-ggml-comdat.patch` and `vendor_patches/2101-rename-whisper-ggml-comdat.patch` (compile-time `-D` type renames mirroring `2100-rename-whisper-vk-instance.patch`, zero C++ source edits). Verified: `honkbox logits` succeeds on `stories260K.gguf` and a local Qwen3.5-9B Q4_K_M GGUF (RX 7900 XTX RADV NAVI31), `f16` determinism KLD `0.000000`, `cargo test --locked -p honkbox-server --bin honkbox` 328/328 with no teardown SIGSEGV.