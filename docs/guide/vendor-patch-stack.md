# Vendored toolchain: patch stack and bump contract

This page is the applied-patch ledger at the current pin plus the regression
checklist for a vendor rev bump. It records what `vendor/` should look like
after a converged sync and which gates catch the loss of each patch. It does
not own a bump: `.plan/tickets/TASK-llm-landscape-vendor-bump-survey.md`
(Status: proposed) owns the next llama.cpp rev move.

Authority: `vendor.manifest.toml` is the source of truth for pins and patch
order (`vendor.manifest.toml:1-17`); this page mirrors it and must be updated
with any manifest change.

## How sync works

`vendor/` is gitignored scratch, never committed. One command converges it:

```bash
bun scripts/vendor-patches.ts sync            # converge vendor/ from the pins
bun scripts/vendor-patches.ts sync --dry-run  # report only; no network, no mutation
```

- The manifest pins one git tree (`vendor/diffusion-rs` at a full-SHA `rev`,
  `vendor.manifest.toml:31-34`), five nested copies materialized inside it at
  their own revs (`[[vendor.nested]]`, `vendor.manifest.toml:115-140`), and
  four crates (`[[vendor.crate]]`: three sha256 tarballs + `llama-cpp-sys-4`
  as a git checkout, `vendor.manifest.toml:66-114`). A crate may instead pin a git checkout
  (`git-url`/`git-rev`/`git-subdir` + `git-submodules` overrides), stamped by
  `.crate-git-rev` (`scripts/vendor-patches.ts` `ensureCrateGit`).
- Patches apply in declared manifest order with `git apply`. A missing file or
  a failed hunk is a loud error naming the patch, never a silent skip
  (`vendor.manifest.toml:10-17`; `scripts/vendor-patches.ts:15-18`).
- Idempotence: an already-applied patch (reverse `--check` passes) is skipped,
  so re-running sync is safe. Applied detection is a **top-down prefix**: the
  first patch from the end that reverse-checks defines the applied prefix,
  because later patches shadow earlier reverse context
  (`scripts/vendor-patches.ts:663-676`).
- `--dry-run` performs no network and no mutation and exits non-zero when sync
  would change or refuse anything; a converged tree reports
  `vendor: dry-run: tree is converged` (`scripts/vendor-patches.ts:20-25`).
- The escape hatch is `rm -rf vendor/` + sync — there is no `--force` flag
  (`vendor_patches/README.md:8`, `scripts/vendor-patches.ts:23`).
- Sync also stages the `glslc` slot limiter into `.cargo/glslc-limit/`
  (Linux only) so ggml Vulkan shader builds cannot fork hundreds of `glslc`
  children; see `AGENTS.md:88` and `scripts/vendor-patches.ts:702-739`.
- CI runs sync before every cargo job
  (`.github/workflows/ci.yml:46,123,156,200,230,251,284,308,329,366,395`; the
  vendor-patches job syncs twice at `:351,353`).
- Agentic rule: run sync before **any** cargo command in a fresh worktree
  (`AGENTS.md:35`).

## Patch ledger at the current pin

Pins (all full-SHA / sha256, `vendor.manifest.toml`): diffusion-rs
`89dcf933f754a173c31b2db30ca3df14ec899dac` (`:33`); nested audio.cpp
`61c7838b` (`:115-119`), stable-diffusion.cpp `5dcfa798` (`:121-125`), ggml
`eeda9ec4` (`:127-130`), libwebp `0c9546f7` (`:136`), libwebm `5bf12267`
(`:138-140`); crates llama-cpp-sys-4 0.12.0 git (`:66-75`), llama-cpp-4 0.12.0
tarball (`:94-99`), audio-cpp-sys 0.9.0 (`:101-106`), whisper-rs-sys 0.15.0
(`:109-114`). Declared patch entries: **28**
(`vendor.manifest.toml:34,70,99,106,114`): 12 diffusion-rs, 3
llama-cpp-sys-4, 4 llama-cpp-4, 4 audio-cpp-sys, 5 whisper-rs-sys.
Sequence prefixes are not unique: two diffusion-rs entries share `0009`
(`0009-sd-link-source-selector.patch`, then `0009-video-generation-api.patch`
in manifest order); apply order is list position, not filename order.

"Reverse" = read-only `git apply --check --reverse` probes documented in
`.tmp/research/vendor-applied-state-bump-contract-2026-12-05.md:28-43`
(2026-12-05 stack, then 14 entries; the five patches landed or reshaped since
are marked below). The 2100/2101 overlap note at `:22,101` still applies:
`2101` embeds the `2100` hunk, so dropping or reordering `2101` during a bump
can re-apply `2100` a second time.

| # | Patch | Vendored tree | What it changes | Loss symptom / catching gate |
|---|---|---|---|---|
| 1 | `0000-sd-cpp-5dcfa79-ffi-port.patch` | diffusion-rs | C-ABI port to sd.cpp `5dcfa79`: deletes `.gitmodules`, renames result struct/free fn, adds ControlNet symbols (reverse shadowed; applied per prefix) | Bindgen/API mismatch vs `vendor/diffusion-rs/src/api.rs`; `cargo build --locked` (sd path) fails to compile or link |
| 2 | `0001-no-free-of-null-context.patch` | diffusion-rs | Never `free_sd_ctx(NULL)` on failed `new_sd_ctx` (reverse OK) | Null-pointer free/abort when SD model init fails; hard to catch in CI — review-level |
| 3 | `0002-sd-cpp-log-wire.patch` | diffusion-rs | `HONKBOX_SD_LOG=1` forwards sd.cpp C++ logs (reverse shadowed; callback marker in `src/api.rs`) | C++ logs vanish with `HONKBOX_SD_LOG=1`; manual smoke |
| 4 | `0003-sys-cargo-lints-allow.patch` | diffusion-rs/sys | Allow lints in bindgen-generated `bindings.rs` (reverse OK) | `bun run lint:rs` (`package.json:57`, clippy `-D warnings`) fails on generated code |
| 5 | `0004-gen-img-control-image.patch` | diffusion-rs | Load `config.control_image` into `sd_image_t` (reverse shadowed) | ControlNet requests render without the control image; `cargo test --workspace --locked` (`.github/workflows/ci.yml:171`) compiles, behavior untested in CI |
| 6 | `0005-gen-img-control-type.patch` | diffusion-rs | Wire ControlNet type/load/unload/`str_to_sd_control_type` symbols (reverse shadowed) | Undefined-symbol link error in sd path; `cargo build --locked` |
| 7 | `0006-sd-cancel-generation.patch` | diffusion-rs | `CancelHandle` + `sd_cancel_generation` polling (reverse OK) | `crates/server/tests/cancel.rs` in the server test suite (`package.json:55`) fails on the cancel path |
| 8 | `0007-localize-sd-ggml.patch` | diffusion-rs/sys | Localize sd.cpp ggml globals (reverse OK) | Duplicate `ggml_*` symbols: `bun scripts/check-default-link.ts` (`.github/workflows/ci.yml:237`); named cargo warning `honkbox-sd[0007-…]` when vendor/ is missing (`vendor.manifest.toml:36-39`) |
| 9 | `0008-rename-sd-ggml-comdat.patch` | diffusion-rs/sys | F1: cxxflag-rename sd weak COMDAT C++ types so they stop folding with llama.cpp 0.12.0 (reverse OK) | Same default-feature link gate (`bun scripts/check-default-link.ts`) |
| 10 | `0009-sd-link-source-selector.patch` | diffusion-rs/sys | build-script link-source selection (`HONKBOX_*_LINK_SOURCE` seams); landed after the 2026-12-05 audit, reverse-confirmed 2026-12-09 by `sync --dry-run` (already applied) | `HONKBOX_SD_LINK_SOURCE` selection; `cargo build --locked -p honkbox-server` |
| 11 | `0009-video-generation-api.patch` | diffusion-rs | Video-generation result API symbols (`free_sd_video_generation_result` etc.); landed after the 2026-12-05 audit, reverse-confirmed 2026-12-09 by `sync --dry-run` (already applied) | sd path compile/link failure; `cargo test --workspace --locked` |
| 12 | `0010-video-upscale-api.patch` | diffusion-rs | Video-upscale API over the sd.cpp video-upscaler C surface (`new_video_upscaler_ctx`/`upscale_video`/`free_video_upscaler_ctx`); landed on master `42b2aae0` (TASK-upscale-video-entry) | `cargo test --locked -p honkbox-sd-core video_upscale` fails to compile/link; `bun scripts/vendor-patches.ts sync --dry-run` |
| 13 | `1000-llama-cpp-sys-4-vendor-hash-link.patch` | llama-cpp-sys-4 0.12.0 | F1: emits missing `static=vendor-hash` link directive for `mtmd-helper.cpp` (reverse OK) | Undefined-symbol link error in any binary touching the mtmd/vision path (`vendor.manifest.toml:48-55`); `cargo build --locked -p honkbox-server` default features |
| 14 | `1200-llama-cpp-sys-4-link-source.patch` | llama-cpp-sys-4 0.12.0 | F1: build-script `HONKBOX_LLAMA_LINK_SOURCE` identity validation, zero C++ change (header `# Layer: F1`; reverse-confirmed 2026-12-09 via `sync --dry-run`) | Link-source identity gate refuses a wrong prefix; `cargo build --locked -p honkbox-server` |
| 15 | `1100-llama-cpp-4-moe-cache-cpu-share.patch` | llama-cpp-4 0.12.0 | F1: safe builder `with_moe_cache_cpu_share` (reverse OK) | Compile error in the llm-worker caller (no safe way to set the share, `vendor.manifest.toml:87-93`); `bun run lint:rs` |
| 16 | `1200-audio-cpp-sys-lib-source-selector.patch` | audio-cpp-sys 0.9.0 | build-script lib-source selector (stored CRLF on purpose to match tarball bytes; landed 2026-12-05/06) | `--features audio-cpp` build compiles the unpatched build script; CRLF incident `.tmp/intercom/FIXED-vendor-sync-crlf-patch-2026-12-06.md:11-18`. Gate unverified: no CI job builds `audio-cpp` |
| 17 | `2000-localize-whisper-ggml.patch` | whisper-rs-sys 0.15.0 | Localize whisper.cpp ggml globals (reverse OK) | Duplicate `ggml_*` symbols in default-feature test binaries: `bun scripts/check-default-link.ts`; named warning `honkbox[2000-localize-whisper-ggml]` (`vendor.manifest.toml:36-39`) |
| 18 | `2100-rename-whisper-vk-instance.patch` | whisper-rs-sys 0.15.0 | Rename whisper `vk_instance_t` weak statics — fixes the teardown SIGSEGV (reverse OK, also forward-checks OK) | `vk_instance_t::~vk_instance_t()` SIGSEGV after all tests pass: `cargo test --locked -p honkbox-server` (`package.json:55`) must exit 0 with no teardown crash; incident receipt `native-vulkan-test-teardown-sigsegv` |
| 19 | `2101-rename-whisper-ggml-comdat.patch` | whisper-rs-sys 0.15.0 | F1: rename remaining whisper ggml/vk weak COMDAT types (reverse OK; embeds the `2100` hunk — see overlap note above) | Default-feature link gate (`bun scripts/check-default-link.ts`) |
| 20 | `2200-whisper-link-source.patch` | whisper-rs-sys 0.15.0 | F1: whisper build-script link-source gate (`honkbox-lib-identity.toml` identity manifest; reverse-confirmed 2026-12-09 via `sync --dry-run`) | Link-source identity gate; `cargo build --locked -p honkbox-server` |
| 21 | `1300-llama-cpp-sys-4-chat-shim-oaicompat.patch` | llama-cpp-sys-4 0.12.0 (git @74e7f44) | F1: adapt chat_shim to the new `common/chat.h` API (tool_choice struct + 2-arg parse); behavior-preserving for in-contract inputs | chat_shim.cpp fails to compile vs new headers; `cargo build --locked -p honkbox-server` / codegen:check |
| 22 | `1310-llama-cpp-4-drop-decision-order.patch` | llama-cpp-4 0.12.0 | F1: delete `LlamaDecisionOrder` + `set_decision_order` + dead test + dangling doc links (upstream removed the C API with no replacement); zero in-workspace users | E0425 `llama_decision_order` in wrapper build; `cargo build --locked -p honkbox-server` / codegen:check |
| 23 | `1320-llama-cpp-4-quantize-params-defaults.patch` | llama-cpp-4 0.12.0 | F1: fill 9 new quantize-params fields (nulls, target_bpw -1.0 / target_size -1 unset sentinels); inactive fill preserves old behavior, knob exposure deferred (ticket) | E0063 missing-field error in wrapper build; `cargo build --locked -p honkbox-server` / codegen:check |
| 24 | `1330-llama-cpp-4-split-mode-builder.patch` | llama-cpp-4 0.12.0 | F1: `LlamaSplitMode` enum + `with_split_mode` builder (mirrors `LlamaLoadMode`); consumed by the llm-worker NullResult CPU fallback (`NONE` + `main_gpu=-1` is the only CPU-only device selection upstream) | Compile error in the llm-worker fallback caller; `cargo build --locked -p honkbox-server`; Vulkan repro must exit 0 via the loud CPU fallback |

Loss of a whole crate pin is caught earlier than any patch gate: the
stamp under each vendored crate dir (`.crate-sha256` for tarball crates,
`.crate-git-rev` for the git-source `llama-cpp-sys-4`) must match the
manifest pin (sha256, or git rev + submodule revs + workspace-dep specs)
or sync re-fetches/refuses (`scripts/vendor-patches.ts` `ensureCrate` /
`ensureCrateGit`), and manifest validation rejects non-full-SHA revs and
non-64-hex sha256 (`scripts/vendor-patches.ts` `parseCrate`).

## Bump checklist

Ordered cheapest-first within each phase. Anchors: gate definitions
`package.json` and `.github/workflows/ci.yml`; procedure precedent
`.plan/tickets/TASK-vendor-llama-cpp-sys-bump-0.12.0.md`; gate matrix
`.tmp/research/vendor-applied-state-bump-contract-2026-12-05.md:55-67`.

### Pre-bump

1. Record the decision: owner, approver, trigger (no standing cadence exists —
   open question, `vendor-applied-state-…-2026-12-05.md:96-100`).
2. `bun scripts/vendor-patches.ts sync --dry-run` must exit 0 (`tree is
   converged`) on the **old** pin; this proves the stack applies cleanly
   before you move anything.
3. Snapshot the ledger: `git ls-tree HEAD vendor_patches/` file list +
   `sha256sum vendor_patches/*.patch`; record the hashes in the bump ticket.
4. Record the applied prefix from a real sync's `patches already applied (N)`
   line (`scripts/vendor-patches.ts:741-743`) — N must equal the declared
   entry count (28 today).

### The bump

1. Edit `vendor.manifest.toml` rev/sha entries and `Cargo.toml`/`Cargo.lock`
   deliberately; full SHA + 64-hex sha only (`--locked` contract,
   `AGENTS.md:76`; bump precedent `TASK-vendor-llama-cpp-sys-bump-0.12.0.md`).
2. `rm -rf vendor/` + real sync. A patch whose context drifted fails loudly
   with its filename; regenerate patches lowest layer first (F0 → F4, `0000`
   first) and re-sync (`vendor_patches/README.md:65-72`).

### Post-bump regression gates (in order)

1. `bun scripts/vendor-patches.ts sync --dry-run` exit 0 (converged) — cheapest
   full check that the regenerated stack is complete and ordered.
2. Real sync ×2: the second run must apply 0 patches (CI runs sync twice for
   exactly this reason, `.github/workflows/ci.yml:351,353` per
   `vendor-applied-state-…-2026-12-05.md:52`). Applied count must equal the
   declared count (28).
3. NOTICE / license: update the static rev lines in `about.hbs`, regenerate
   with `bun run notice`, then `bun run notice:check` (regenerates **and**
   diffs NOTICE, `package.json:84`; CI job `.github/workflows/ci.yml:290`).
   Then `bun run deny` (`ci.yml:256`) and `bun run spdx` (`ci.yml:270`) — a
   rev bump can change transitive licenses.
4. api-types / TS contract is untouched by a vendor bump but still gated:
    `bun run codegen:check` and `bun run docs:check` (`package.json:85,63`).
5. Link gate: `bun scripts/check-default-link.ts` — **mandatory for any
    llama/sd/whisper rev bump** (`ci.yml:237`); catches duplicate `ggml_*`
    symbols (incident `duplicate-ggml-symbols`).
6. Native teardown: `cargo test --locked -p honkbox-server` (`package.json:55`)
    — **mandatory for llama/sd/whisper bumps**; must pass with no teardown
    SIGSEGV (the `vk_instance` rename regression, incident
    `native-vulkan-test-teardown-sigsegv`, fixed by patch #17).
7. Full compile/test: `cargo test --workspace --locked` plus the CPU-only
    lane (`ci.yml:171,181`), `bun run lint:rs` clippy (`package.json:57`).
8. Numerics only if the new rev/patch touches the C++/shader/context numeric
    surface: `bun run bench:llm:kld` with the recorded ceiling flags and
    `scripts/llm-bench/` ceiling t/s before/after
    (`vendor_patches/README.md:48-59`).
9. If the llama arch surface moved: re-run the arch survey
    (`src/llama-arch.h` grep for the shortlist) and per-family Vulkan smokes
    (`.plan/tickets/TASK-llm-landscape-family-vulkan-smoke.md`).

**Rollback trigger**: any loud sync refusal that needs a regenerated patch
whose new hunks change semantics (not just context), any link-gate or teardown
failure at steps 5-6, or a KLD above the ceiling at step 8 → revert the
manifest rev/sha commit and re-sync; `rm -rf vendor/` + sync converges back to
the old pin because every pin is a detached rev
(`scripts/vendor-patches.ts:12-14`).

## Known incident classes

- **Duplicate ggml symbols** — three strong `ggml_*` copies in
  default-feature test binaries; fixed by `0007`/`2000` localization;
  detected by `bun scripts/check-default-link.ts`. Evidence:
  `.tmp/intercom/FIXED-MC-09-2026-11-30.md:28,79`,
  `.tmp/intercom/FIXED-MC-09b-2026-11-30.md:28,69,78`.
- **Native Vulkan teardown SIGSEGV** — colliding whisper `vk_instance` weak
  statics; fixed by `2100`/`2101`; detected by
  `cargo test --locked -p honkbox-server`. Evidence:
  `.tmp/intercom/FIXED-master-stabilization-2026-12-01.md:18-19`,
  `.tmp/gate-native-teardown-2026-12-03.log`.
- **CRLF / line-ending patch failures** — Windows `core.autocrlf=true` checked
  patches out with CRLF against LF tarball bytes; fixed by byte-exact apply
  with LF fallback
  (`.tmp/intercom/FIXED-vendor-sync-line-endings-2026-11-29.md:5-14`).
  A second variant followed: a patch stored CRLF **on purpose** (targets a
  CRLF tarball file) was broken by the LF normalization
  (`.tmp/intercom/FIXED-vendor-sync-crlf-patch-2026-12-06.md:11-18`); the
  follow-up is `.plan/tickets/BUG-vendor-sync-whisper-patch-reapplies.md`.
- **Missing-vendor-archive warnings** — building without a synced vendor/ tree
  makes `0007`/`2000` emit named cargo warnings instead of localizing ggml
  (`vendor.manifest.toml:36-39`). Root rule: sync before any cargo command
  (`AGENTS.md:35`).
- **2100/2101 re-apply trap** — `2101` embeds the `2100` hunk; dropping or
  reordering `2101` can apply `2100` twice. Tracked in
  `.plan/tickets/BUG-vendor-sync-whisper-patch-reapplies.md` and
  `vendor-applied-state-…-2026-12-05.md:22,101`.
