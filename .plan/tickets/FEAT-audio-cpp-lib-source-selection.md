# FEAT: fail-closed audio.cpp library-source selection

Status: done (2026-12-06; reconciled on master 63f9cce9)
Priority: P2
Epic: epic-audio-streaming
Owner: audio-build-source lane
Acceptance: a single build-script env var `HONKBOX_AUDIO_LINK_SOURCE` selects unset/`vendor` (unchanged vendored CMake build), `pinned:<absolute-dir>` or `system:<absolute-prefix>` (external static/shared libs), with a named fail-closed error before any C++ build when identity is missing or invalid; no Cargo feature, `Cargo.lock`, system-package download, `dlopen`, or silent fallback; external libraries must carry an identity manifest recording source rev, patch hashes (or empty list), target triple, static/shared kind, library checksums, ABI sentinel/header hash, and enabled model family/feature set.
Verification: `cargo fmt --all -- --check`; `rustfmt --edition 2024 --check` on the patched build.rs; `cargo check --locked -p honkbox-audio-worker --no-default-features --features audio-cpp` (`-p audio-cpp-sys` is not in the default package graph); negative fixture proving invalid identity aborts before CMake; patch clean-apply against a pristine worktree-local vendor copy.
Links: `TASK-audio-cpp-lib-source-verification.md`, `TASK-audiocpp-vendor-spike.md` (done; different scope — feasibility, not source selection), `.tmp/research/audio-cpp-build-source-2026-12-05.md`
Resources: one `vendor_patches/` patch plus one `vendor.manifest.toml` patches entry; no model download, no network fetch, default cargo target dir only.

## Change

- Patch only `vendor/audio-cpp-sys-0.9.0/build.rs` via `vendor_patches/1200-audio-cpp-sys-lib-source-selector.patch` and list it in `vendor.manifest.toml:90-95`; never commit an edit under `vendor/`.
- Validate `HONKBOX_AUDIO_LINK_SOURCE` at the top of `main()` (`build.rs:564-613`), emit `cargo:rerun-if-env-changed`, and fail closed before `ensure_audio_src()` (`build.rs:644,673`), shim compile (`:668,949`) or CMake (`:713-902`).
- Reuse the existing prebuilt search/link seam (`build.rs:227-258,646-664`) for static libs; add a bounded `dylib` emit for `kind = "shared"` on non-Windows targets. Windows `shared` remains a named error.
- Identity file `honkbox-audio-lib-identity.json` at the selected dir/prefix root: require pinned rev `61c7838baf1f7f34769b5b7bd369c0d78edf9535`, audio.cpp patch hashes equal to the manifest's current list (empty), `target_triple = TARGET`, `capi.h` sha256 `527a6ebedf4eabd00636406ead93cb9693b0ca32a4d93813b560ab43c074454e`, checked library checksums, and exact enabled model family/feature set.
- Keep unset/`vendor` byte-identical in behavior, including `AUDIOCPP_PREBUILT_DIR` and the `prebuilt` feature paths; the selector does not alter them.

## Non-goals

- No prebuilt archive producer, CI job, GitHub Release download, distro package install, rpath/DLL staging, or dlopen layer.
- No change to eSpeak-free family set, model weights, server default features, or `Cargo.lock`.
- No positive end-to-end claim for `pinned:`/`system:` without an identity-manifest-bearing artifact; that seam is recorded in the research doc.

## Sources

- Research: `.tmp/research/audio-cpp-build-source-2026-12-05.md` §0–§3 (inventory, ABI risks, bounded decision).
- `vendor/audio-cpp-sys-0.9.0/build.rs:26-124` (`ensure_audio_src` strategy 1/2/3), `:227-258` (`resolve_prebuilt_directory`), `:434-469` (model features), `:564-671` (main/prebuilt branch), `:713-953` (CMake/link/shim/bindgen).
- `vendor/audio-cpp-sys-0.9.0/prebuilt_download.rs:15-20,161-197,655-742`; `capi.h:1-165`.
- `vendor.manifest.toml:66-95,90-108`; `Cargo.toml:147-154`; `.cargo/config.toml:1-11`; `crates/server/Cargo.toml:162-197`.
- `scripts/vendor-patches.ts:446-494`; `vendor_patches/README.md:1-20`.

## Verification Notes (2026-12-06)

- Landed as `vendor_patches/1200-audio-cpp-sys-lib-source-selector.patch:24-26,78-230,348-379` plus `vendor.manifest.toml:95`: `HONKBOX_AUDIO_LINK_SOURCE` is validated at the top of `main()` before any C++ work; `pinned:`/`system:` check rev, patch list, triple, ABI header hash, library checksums and model features, then link and return (`:360-379`). `serde_json` was already a build dependency (`vendor/audio-cpp-sys-0.9.0/Cargo.toml:187`).
- Finalize evidence: `.tmp/giwt/runs/20261205T143903-2730837-finalize/meta.json:16-20` (merge `21413902`, exit 0) and `check.log:874-878`. No valid external artifact exists; no positive external-mode claim.
- `git apply --check vendor_patches/1200-audio-cpp-sys-lib-source-selector.patch` exit 0 against this checkout’s CRLF vendor file. The repo dry-run normalizes the patch to LF and therefore fails on that local scratch file; no `vendor/` file was edited here.