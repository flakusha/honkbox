# FEAT: bounded link-source selection for remaining native crates

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress (2026-12-06; whisper patch and shared gate landed, ort build.rs hook open)
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: whisper-rs-sys and ort gain the shared `HONKBOX_<CRATE>_LINK_SOURCE` contract (`HONKBOX_WHISPER_LINK_SOURCE`, `HONKBOX_ORT_LINK_SOURCE`): unset or `vendor` is today's behavior, `pinned:<absolute-dir>` and `system:<absolute-prefix>` require a complete identity manifest and fail closed on any missing or mismatched field, with no silent fallback, no Cargo feature, no `Cargo.lock` change, no system-package download and no dlopen.
Verification: `cargo fmt --all -- --check`; `cargo test --manifest-path tools/native-lib-source/Cargo.toml`; `cargo check --locked -p whisper-rs-sys`; `cargo check --locked -p honkbox-audio-worker --no-default-features --features vad`; patch-stack `git apply --check` against a pristine vendor copy. Full results in the two verification tickets.
Links: `.tmp/research/other-native-build-sources-2026-12-05.md`; `TASK-whisper-link-source-verification.md`; `TASK-ort-link-source-gate-verification.md`; `vendor.manifest.toml`; `tools/native-lib-source/src/lib.rs`
Resources: worktree-local gitignored `vendor/` copy, the cached whisper-rs-sys crate tarball, temp identity fixtures; no network, model download, GPU, CI or benchmark.

## Context

The repo vendors the CMake backends llama.cpp, stable-diffusion.cpp, whisper.cpp and audio.cpp and pins their source via `vendor.manifest.toml`. Only the vendor path can currently be built. Operators with a validated prebuilt/static or system prefix have no way to select it without editing `vendor/` (forbidden) or downloading binaries at build time. Other lanes own llama.cpp, sd.cpp and audio.cpp; this ticket covers only the remaining material native crates.

## Scope / contract

- One env var per crate: `HONKBOX_WHISPER_LINK_SOURCE` / `HONKBOX_ORT_LINK_SOURCE`. Accepted values are exactly unset, `vendor`, `pinned:<absolute-dir>`, `system:<absolute-prefix>`; any other value, a relative path, a missing directory or an invalid identity is a named hard failure before any compile/download command runs.
- Identity file `<selected-root>/honkbox-lib-identity.toml` records `source_rev`, `patch_hashes`, `target_triple`, `kind`, `library_checksums`, `abi_sentinel`, `header_sha256`, `backend_flags`. Validation checks the current target, patch digests against `vendor_patches/`, library and header sha256 digests, sentinel presence, static/shared kind and the exact backend flag set.
- `vendor` (default) never reads the env selector's identity path and leaves existing build scripts untouched; there is no silent downgrade from an explicit source to vendor.
- SHA-256 is std-only inside `tools/native-lib-source/src/lib.rs` so the shared code can be included by a vendored build script without new build-dependencies.

## Crates implemented

- `whisper-rs-sys` 0.15.0: vendor patch `2200-whisper-link-source.patch` (F1, registered in `vendor.manifest.toml`) includes the shared selector and gates `Config::build()`; a selected prefix emits link search/kind directives and returns before CMake. The 2000/2100/2101 patches are unchanged.
- `ort` / `ort-sys` 2.0.0-rc.15: standalone gate `tools/native-lib-source` validates the identity, then exports the existing upstream seams `ORT_LIB_PATH`, `ORT_SKIP_DOWNLOAD`, `ORT_OFFLINE`, `ORT_PREFER_DYNAMIC_LINK` and execs the wrapped cargo command. ort-sys stays the published tarball; the exact remaining seam (no build.rs identity hook without vendoring + a `Cargo.lock` rewrite) is recorded in the research doc and verification ticket.

## Explicitly skipped

- llama-cpp-sys-4, llama-cpp-4, diffusion-rs-sys/sd.cpp, audio-cpp-sys: other parallel lanes; no duplicate flag, patch or ticket here.
- `libsqlite3-sys` (bundled SQLite C) and `zstd-sys` (bundled C): small `cc` builds with no material C++ graph and no provider/ABI seam in use. This is a scope judgment, not a measured timing claim.
- `openssl-sys`: not a current link path (workspace uses rustls); `ring`, `bindgen`, `cmake`, `cc` are Rust/assembly or build tools, not native link sources.

## Reconciliation

- `TASK-audiocpp-vendor-spike.md` established the multi-ggml/COMDAT precedent; this ticket only carries it into the whisper identity fields.
- `TASK-vendor-llama-cpp-sys-bump-0.12.0.md` owns the 2100/2101 COMDAT fix; those patches are not edited here, 2200 is appended after them.
- No ort-specific build-source ticket exists in this worktree; the ort pin is only referenced by `TASK-audio-vad-surface.md` and `TASK-ocr-paddle-onnx-backend.md`.

## Acceptance criteria

- [ ] Both env vars accept only the four documented forms and fail closed on bad identity before compilation; negative fixture proves the wrapped command is never executed.
- (OPEN GAP) True for whisper via patch 2200, but `ort` is only gated by the `native-lib-source` command wrapper: a direct `cargo check -p ort` bypasses identity validation (see `TASK-ort-link-source-gate-verification.md:21-23`). Adding a build-script hook requires vendoring ort-sys and rewriting `Cargo.lock`, which this ticket forbids.
- [ ] `vendor`/unset builds keep the existing CMake (whisper) and ort-sys behavior unchanged.
- [ ] Patch stack applies cleanly to a pristine whisper-rs-sys tarball after 2000/2100/2101; `vendor/` is never edited directly.
- [ ] No Cargo feature, no `Cargo.lock` change, no dependency added, no download/dlopen path introduced.

## Non-goals

- No llama/sd/audio lane work, no release packaging, no onnxruntime distribution fix, no license/advisory decision for ort, no real prebuilt library or model is shipped, no performance or numerical-parity benchmark.

## Sources

- Local research: `.tmp/research/other-native-build-sources-2026-12-05.md` (per-crate inventory, seams, ABI risks, skip rationale, `[Inference]` labels).
- Code anchors: `vendor.manifest.toml:31-39,96-108`; `Cargo.toml:102-107,130-159`; `vendor_patches/2000-localize-whisper-ggml.patch`, `vendor_patches/2100-rename-whisper-vk-instance.patch`, `vendor_patches/2101-rename-whisper-ggml-comdat.patch`; `tools/native-lib-source/src/lib.rs:12,26,49,65,78,123,299,319`; `tools/native-lib-source/src/main.rs`.
- Upstream build paths: `vendor/whisper-rs-sys-0.15.0/build.rs:105-117,119-174,181-191,325-345`; local registry `ort-sys-2.0.0-rc.15/build/main.rs:25-78`, `build/vars.rs:5-15`, `src/version.rs:17`.

## Verification Notes (2026-12-06)

- Shared validator `tools/native-lib-source/src/lib.rs:12-23,49-75,87-224` (eight required fields, patch/library SHA-256, triple, kind, sentinel, backend flags) is included by `vendor_patches/2200-whisper-link-source.patch:14-15,26-65` before `Config::build()`; `tools/native-lib-source/src/main.rs:64-79` exports the ort seams only after `select()` succeeds.
- Registered at `vendor.manifest.toml:103`; `cargo test --manifest-path tools/native-lib-source/Cargo.toml` exit 0 on master (5 tests, including `tests/negative_identity.rs:18-52`); finalize exit 0 at `.tmp/giwt/runs/20261205T145322-2885595-finalize/meta.json:20` (merge `63f9cce9`).
- No real prebuilt library was built; the ort bypass recorded above is the remaining seam, not a closed item.
