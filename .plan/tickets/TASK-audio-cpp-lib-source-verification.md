# TASK: narrow verification and attribution for audio.cpp library-source selection

Status: proposed
Priority: P2
Epic: epic-audio-streaming
Owner: audio-build-source lane
Acceptance: the selector patch applies cleanly to a pristine worktree-local vendor copy, an invalid-identity fixture fails in the build script before any C++ compile or CMake invocation, Rust formatting is clean, and a scoped locked check of `audio-cpp-sys` succeeds; every command and exit code is recorded, with no full-suite/CI/benchmark claim.
Verification: `git apply --check` against a pristine copy; negative fixture via `HONKBOX_AUDIO_LINK_SOURCE` with output showing the named identity error and no compiler/CMake lines; `rustfmt --edition 2024 --check` on the patched build.rs; `cargo check --locked -p honkbox-audio-worker --no-default-features --features audio-cpp`.
Links: `FEAT-audio-cpp-lib-source-selection.md`, `.tmp/research/audio-cpp-build-source-2026-12-05.md`
Resources: default cargo target dir only; no sccache, no new caches, no model download, no network fetch.

## Change

- Build a pristine vendor copy from the pinned crate tree in worktree-local `.tmp/`, then `git apply --check` the new patch with repo-root-relative `a/vendor/...` and `b/vendor/...` headers.
- Run the build-script negative fixture first: relative path, unknown scheme, missing manifest, wrong rev/triple/header hash, and wrong model set must each produce a named panic before `ensure_audio_src`, `cc`, bindgen, or CMake is reached. Record exit codes.
- Run `rustfmt --edition 2024 --check` on the patched vendored build.rs (`cargo fmt --all` does not cover path dependencies); run `cargo check --locked -p honkbox-audio-worker --no-default-features --features audio-cpp` as the narrowest existing gate — `-p audio-cpp-sys` did not match any package in the default graph (the `audio-cpp` feature is non-default, `crates/server/Cargo.toml:162-197`).
- Record the attribution gap: an external library selected by `system:`/`pinned:` is outside the Cargo graph, so `cargo-about`/NOTICE cannot see it; any future consumer must carry the manifest in artifact metadata. No license change is made in this lane.

## Non-goals

- No full `bun run check`/CI, workspace-wide test, release build, Vulkan/lavapipe smoke, or benchmark.
- No positive `pinned:`/`system:` build claim without a real manifest-bearing artifact.
- No `giwt sync`, `giwt finalize`, generated `.plan` artifacts, or git issue mutation.

## Sources

- Research: `.tmp/research/audio-cpp-build-source-2026-12-05.md` §2–§3 and Sources.
- `vendor/audio-cpp-sys-0.9.0/build.rs:564-953` (fail-before-build ordering), `:227-258` (prebuilt seam); `vendor.manifest.toml:90-108`.
- `vendor_patches/README.md:10-20`; `scripts/vendor-patches.ts:446-494`.