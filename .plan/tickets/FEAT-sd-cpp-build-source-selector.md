# FEAT: sd.cpp fail-closed build-source selector

Status: done (2026-12-06; reconciled on master 63f9cce9)
Priority: P2
Epic: epic-native-build-sources
Owner: unassigned
Acceptance: one build-script env var `HONKBOX_SD_LINK_SOURCE` selects `unset`/`vendor` (default, exactly today's vendored CMake build), `pinned:<absolute-dir>`, or `system:<absolute-prefix>`; the two external modes require a strict identity manifest (source revs, ABI-affecting patch hashes, target triple, static/shared kind, per-library SHA-256, exported ABI sentinel, public-header hash, backend flags) and fail with named errors on any missing or mismatched field, with no silent fallback, no Cargo feature, no lockfile change, no package download and no dlopen. On a valid manifest the script emits real link directives for the declared libraries and stops before CMake/C++ compilation. Patch is applied only through `vendor_patches/` plus `vendor.manifest.toml`; never by editing `vendor/` tracked files.
Verification: `git apply --check` of the new patch against a pristine patched vendor `build.rs`; `rustfmt --check` of that patched copy; negative fixtures for missing path, malformed manifest, wrong rev/patch hash/header hash/sentinel, wrong target and wrong backend flags, each exiting before any compiler or cmake process starts; `cargo check --locked -p diffusion-rs-sys` with the selector unset in the default cargo target dir. No full `bun run check`, CI or benchmark.
Links: `.tmp/research/sd-cpp-build-source-2026-12-05.md` §§0-5; `vendor/diffusion-rs/sys/build.rs#8645:12-283,285-414`; `vendor/diffusion-rs/sys/Cargo.toml#F8AE:71-88`; `vendor.manifest.toml#0593:31-39,110-130`; `vendor_patches/0000-sd-cpp-5dcfa79-ffi-port.patch#4CA0`, `0007-localize-sd-ggml.patch#C9AE`, `0008-rename-sd-ggml-comdat.patch#12D0`.
Resources: worktree-local scratch copy of the synced vendor `build.rs`; no model, network, GPU, alternate cargo target dir or sccache.

## Scope

`diffusion-rs-sys` has no prebuilt or system seam at all: `build.rs` always copies
`stable-diffusion.cpp` into `OUT_DIR`, runs bindgen on the vendored headers, then runs
CMake and links the vendored archives (research §1-2). The selector is added as a new
ordered vendor patch (last in `vendor.manifest.toml:34`) so the source of truth stays
`vendor_patches/`; the default path must remain byte-for-byte the current behavior.

The identity manifest is a strict `KEY=value` file (`honkbox-sd-identity.txt`) at the
chosen directory/prefix. Required keys and pinned expectations are in research §4:
diffusion-rs rev `89dcf933…`, sd.cpp `5dcfa798…`, ggml `eeda9ec4…`, SHA-256 of the
three ABI-affecting patches `0000`/`0007`/`0008`, target triple, `static|shared` kind,
comma-separated `name:sha256` library list, sentinel `sd_img_gen_params_to_str`
(`stable-diffusion.h#0D5D:592`), header hash `ff18dc73…`, and backend flags
`cpu|vulkan|metal` derived from the same feature logic as the vendor build.

## Non-goals

No external library build/download, no Cargo feature or `Cargo.lock` change, no new
Rust dependency, no dlopen, no runtime ABI negotiation, no non-Linux external mode,
no NOTICE/license work for externally sourced native code, and no claim that a system
archive carries the `0007` ggml localization or `0008` COMDAT renames. Those remain
documented seams (research §0.4 and §4). No duplicate of the llama/audio lanes'
selectors: this ticket is sd.cpp only.

## Acceptance

- Default build is unchanged when the variable is unset or `vendor`.
- Any invalid value or identity mismatch exits with the named error before
  `config.build()` (`build.rs:247`).
- A valid manifest emits `cargo:rustc-link-search=native=…` and
  `cargo:rustc-link-lib=<kind>=<name>` for every declared library, then returns.
- The patch registers in `vendor.manifest.toml` and applies cleanly in order.

## Verification Notes (2026-12-06)

- Landed as `vendor_patches/0009-sd-link-source-selector.patch:19-42,87-183,236-240,256,264-273`: strict identity keys, named failures, real `rustc-link-search`/`rustc-link-lib` directives and return before CMake, registered at `vendor.manifest.toml:34`.
- Finalize evidence: first attempt 14:18 failed `notice:check` (`.tmp/giwt/runs/20261205T141844-2522615-finalize/check.log:912-913`); rerun 14:35 exit 0 with merge `f302b874` (`.tmp/giwt/runs/20261205T143513-2714380-finalize/meta.json:16-20`, gate chain in `check.log:864-866`).
- No valid external library was produced; the `pinned:`/`system:` positive path remains an untested seam. `bun scripts/vendor-patches.ts sync --dry-run` reports this patch as "would apply" on the local gitignored vendor scratch.
