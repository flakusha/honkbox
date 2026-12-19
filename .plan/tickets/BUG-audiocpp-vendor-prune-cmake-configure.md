# BUG: vendored audio.cpp cannot configure — pruned `tests/` breaks every `audio-cpp` build

Status: proposed
Priority: P0
Epic: none
Owner: unassigned
Acceptance: `bun scripts/vendor-patches.ts sync` followed by `cargo build --release --locked -p honkbox-server --features audio-cpp` configures and links on ubuntu-latest, windows-latest and macos-latest; the cmake configure log contains no `Cannot find source file: tests/...` error; the `release` feature set (`crates/server/Cargo.toml:189`) builds on all three OSes; `capabilities.features.audio_cpp` is true only in a build where the engine actually linked.
Verification: `bun scripts/vendor-patches.ts sync`; `cargo build --release --locked -p honkbox-server --features release` on each of the three CI runners; `grep -c "Cannot find source file" <cmake configure log>` is 0.
Links: `.tmp/research/ReviewedReleaseBuild.md` §0.1, §2, §5.2; `vendor.manifest.toml:104-108`; `vendor/audio-cpp-sys-0.9.0/audio.cpp/CMakeLists.txt:1407,1409,3622`; `scripts/vendor-patches.ts:317-318,662-663`; `crates/server/Cargo.toml:168-171,189`; configure log `.tmp/research/scratch/audiocpp-cfg.log:41-71`
Resources: no GPU; one cmake configure run in a scratch target dir; vendor tree is read-only (never edited by hand)

## Symptom

The vendored audio.cpp checkout cannot be configured by cmake, so the `audio-cpp`
feature — and therefore the `release` feature set — does not build.

```
CMake Error at CMakeLists.txt:1407 (add_executable):
  Cannot find source file:
    tests/soulx_flashhead/components.cpp
CMake Error at CMakeLists.txt:1409 (add_executable):
  Cannot find source file:
    tests/soulx_flashhead/session_test.cpp
CMake Error at CMakeLists.txt:3622 (add_executable):
  Cannot find source file:
    tests/perf/model_perf.cpp
CMake Generate step failed.  Build files cannot be regenerated correctly.
```

(`.tmp/research/scratch/audiocpp-cfg.log:41-71`, configure run 2026-12-01/03 in this
checkout.)

## Evidence

- `vendor.manifest.toml:104-108` — the nested audio.cpp checkout
  (`https://github.com/0xShug0/audio.cpp` @ `61c7838baf1f7f34769b5b7bd369c0d78edf9535`)
  is pruned with `prune = ["docs", "tests", "tools", "examples", "Notebooks", "scripts", "ci"]`;
  `tests` is in that list.
- `vendor/audio-cpp-sys-0.9.0/audio.cpp/CMakeLists.txt:1407`, `:1409`, `:3622` —
  three `add_executable()` calls reference `tests/soulx_flashhead/components.cpp`,
  `tests/soulx_flashhead/session_test.cpp` and `tests/perf/model_perf.cpp`
  unconditionally. `:1407`/`:1409` sit in the model-branch block, `:3622` is top level;
  none of the three is guarded by `ENGINE_BUILD_TESTS` (which `build.rs:773` sets to
  `OFF`).
- `vendor/audio-cpp-sys-0.9.0/audio.cpp/` — the synced tree has no `tests/` directory
  (`ls` lists `CMakeLists.txt`, `app`, `assets`, `external`, `include`, `model_specs`,
  `src`, `webui`, …).
- `scripts/vendor-patches.ts:317-318` (`pruneRepo`) and `:662-663` ("Prune every run
  (idempotent)") — the prune is re-applied on every sync, so a hand-restored
  `tests/` directory does not survive the next `bun scripts/vendor-patches.ts sync`.
- `crates/server/Cargo.toml:168-171` — the server `audio-cpp` feature forwards to
  `honkbox-audio-worker/audio-cpp`; `:189` — the `release` set includes it.

## Impact

- The `release` feature set cannot build on any OS → the whole release pipeline is
  blocked while it is in use.
- Worked around for v1 by shipping the three explicit feature sets that omit
  `audio-cpp` (`.plan/tickets/FEAT-release-builds.md`), which means the shipped
  binaries have **no audio.cpp STT backend** (`capabilities.features.audio_cpp` is
  false) and the Silero VAD path (`audio-vad`) is only present where `ort` links.
- The failure is not local-only: CI syncs the same pruned tree, so the CI build job
  fails identically.

## Proposed direction

Two candidate fixes; the first is a one-line manifest change, the second is a vendored
patch.

1. **Stop pruning `tests`** — drop `"tests"` from the prune list at
   `vendor.manifest.toml:108`. The upstream `tests/` tree then stays in the checkout
   and all three `add_executable()` calls find their sources. Cost: the vendored tree
   grows by the upstream `tests/` size (not measured in this checkout — measure
   `du -sh` on the upstream tarball before choosing), and the three test executables
   are still declared (they are `EXCLUDE_FROM_ALL` / not built by default, so the
   compile cost is nil).
2. **Patch the vendored `CMakeLists.txt`** — add a `vendor_patches/` entry that
   removes or guards the three `add_executable()` blocks (`:1407`, `:1409`, `:3622`),
   e.g. wrapping them in `if (ENGINE_BUILD_TESTS)`. This keeps the tree small and is
   the same mechanism the repo already uses for the whisper/llama patches
   (`vendor.manifest.toml:88,103`). Cost: one patch file to keep in sync with the
   pinned upstream rev `61c7838`.

Pick (1) if the upstream `tests/` tree is small (it is test code, mostly sources);
pick (2) otherwise. Both need a rebuild of the audio.cpp cmake tree
(`cargo clean -p audio-cpp-sys`) because CMake caches the resolved file list.

## Acceptance detail

- The configure step of `audio-cpp-sys` completes with no `Cannot find source file`
  error on all three OSes.
- `cargo build --release --locked -p honkbox-server --features release` succeeds on
  ubuntu-latest, windows-latest and macos-latest (the matrix in
  `.plan/tickets/FEAT-release-builds.md`).
- `capabilities.features.audio_cpp` is true in that build and the STT seam can select
  `--stt-backend audio-cpp` without a named error.
- The vendor tree stays reproducible: `bun scripts/vendor-patches.ts sync` from a
  clean checkout produces the same tree (no manual `git checkout` of pruned paths).
