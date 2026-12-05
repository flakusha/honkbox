# TASK: verify whisper link-source selection

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; rechecked on master 63f9cce9)
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: `HONKBOX_WHISPER_LINK_SOURCE` keeps the vendored CMake build by default and accepts a validated `pinned:`/`system:` prefix through patch 2200, with identity failures before `Config::build()` and unchanged 2000/2100/2101 behavior.
Verification: commands and exit codes recorded below; no full check/CI/benchmark.
Links: `FEAT-native-lib-source-selection-other.md`; `.tmp/research/other-native-build-sources-2026-12-05.md`; `vendor_patches/2200-whisper-link-source.patch`; `tools/native-lib-source/src/lib.rs`; `tools/native-lib-source/tests/negative_identity.rs`
Resources: cached `whisper-rs-sys-0.15.0.crate` extracted under gitignored scratch, worktree-local vendor copy, temp identity fixtures; no network/GPU/model.

## Checks (worktree `tree/feat-native-source-other`)

- [x] Patch stack applies cleanly to the pristine crates.io tarball: extracted `whisper-rs-sys-0.15.0.crate`, then `git apply --check` + `git apply` for `2000`, `2100`, `2101`, `2200` in order — exit 0. Worktree-local vendor copy also accepted 2200 via `git apply` — exit 0. Master checkout `vendor/` was read only.
- [x] `cargo fmt --manifest-path Cargo.toml --all -- --check` — exit 0; standalone `cargo fmt --manifest-path tools/native-lib-source/Cargo.toml -- --check` — exit 0.
- [x] `cargo check --manifest-path Cargo.toml --locked -p whisper-rs-sys` — exit 0 (5 pre-existing bindgen `unnecessary_transmute` warnings in generated `bindings.rs`; no errors from the patch or selector).
- [x] `cargo test --manifest-path tools/native-lib-source/Cargo.toml` — exit 0 (known-vector SHA-256, valid identity resolution, invalid identity rejection, and the negative fixture that proves the wrapped command is not executed).

## Scope notes

- The selector calls `select()` immediately after `DOCS_RS` handling and before `Config::new`; on a selected root it emits `rustc-link-search`/`rustc-link-lib` and returns, so `config.build()` and the 2000 localizer never run. `cargo:WHISPER_CPP_VERSION=external` is emitted rather than claiming an upstream version that was not built.
- Backend flags are derived from the crate's cargo features (`vulkan`, `coreml`, `cuda`, `hipblas`, `intel-sycl`, `metal`, `openblas`, `openmp`, or `cpu`) and must equal the identity manifest's flags exactly.
- `[Inference]` An external static whisper/ggml build still needs the 2000/2100/2101 isolation applied to that build; the selector pins patch digests but cannot recompile a foreign prefix.

## Sources

- Local research: `.tmp/research/other-native-build-sources-2026-12-05.md` § whisper-rs-sys, § Identity manifest contract.
- Code anchors: `vendor.manifest.toml:103`; `vendor_patches/2200-whisper-link-source.patch`; `tools/native-lib-source/src/lib.rs` (`whisper_spec`, `resolve_value`, `validate`, `emit_cargo_links`, `sha256`); `tools/native-lib-source/tests/negative_identity.rs`.
- Upstream: `vendor/whisper-rs-sys-0.15.0/build.rs:105-117,119-174,181-191,325-345`.

## Verification Notes (2026-12-06)

- Patch `vendor_patches/2200-whisper-link-source.patch:14-15,26-65` calls `select()` before `Config::build()`; on a selected root it emits link directives and exits before CMake. Hash/triple/kind/sentinel/backend checks live in `tools/native-lib-source/src/lib.rs:49-62,123-224`.
- Re-ran `cargo test --manifest-path tools/native-lib-source/Cargo.toml` on master: exit 0, 5 tests passed; negative-gate assertion at `tools/native-lib-source/tests/negative_identity.rs:18-52`. Full-suite check exit 0 in `.tmp/giwt/runs/20261205T145322-2885595-finalize/meta.json:20`.
- Reported worktree checks in the Checks section remain the lane records; no new whisper C++ build or extra negative fixture was run here.
