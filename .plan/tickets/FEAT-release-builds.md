# FEAT: v1 release build matrix (per-OS artifacts, feature sets, CI publish)

Status: postponed
Priority: P1
Epic: none
Owner: unassigned
Acceptance: three reproducible release artifacts (linux-x86_64 Vulkan, windows-x86_64 CPU, macos-aarch64 CPU) build from a clean checkout on GitHub-hosted runners, are published on a signed tag with SHA256 sums, and each artifact's `/v1/capabilities` reports exactly the capabilities its compiled feature set contains.
Verification: `bun run check && bun run test`; `bun run codegen:check`; per-OS `cargo build --release --locked -p honkbox-server --features <set>` in a clean checkout; `sha256sum -c <archive>.sha256` on each downloaded artifact; `honkbox --version` on the unpacked binary.
Links: `.tmp/research/ReviewedReleaseBuild.md` (audit: feature graph, build-complexity inventory, size/time budget, risk list, runbook); `crates/server/Cargo.toml:127-226` (feature → capability mapping); `.github/workflows/ci.yml:379-415` (current build matrix)
Resources: no GPU; CI runners only; per-run cargo target dirs (not shared between OS lanes)

## Change

- Ship a per-OS release matrix instead of one feature set for every OS:
  - `linux-x86_64`: `--no-default-features --features vulkan,llm-vision,llm-moe-cache,barcode,ocr-ocrs` (Vulkan is additive — ggml's CPU backend and the sd-core CPU path stay compiled — so this artifact also serves CPU-only machines).
  - `windows-x86_64` and `macos-aarch64`: `--no-default-features --features llm-vision,llm-moe-cache,barcode,ocr-ocrs` (CPU-only; the CI runner has no `glslc` for a Vulkan build and the Vulkan runtime is not guaranteed on the user's machine).
- Keep `audio-cpp` and `audio-vad` out of the v1 feature sets: `audio-cpp` is a heavy CMake build with no measured time/disk budget on 14 GB runners (its earlier CMake configure failure is patched on master by `vendor_patches/1210-audio-cpp-cmake-guard-tests.patch`), and `ort` disables `download-binaries` (`crates/audio-worker/Cargo.toml:28`) with no `ORT_LIB_PATH` link source provisioned in the release workflow (`BUG-ort-no-nonlinux-distribution`). Both drops flip compile-time capability flags; nothing is silently degraded.
- Add a release workflow: tag-triggered build of the three rows above, packaging (`.tar.gz` for linux/macos, `.zip` for windows), SHA256 sums, GitHub Release upload. Signed tags are created and pushed by the user, never by CI.
- Raise the release build timeout: the matrix runs one lane per OS in parallel on separate runners (each runner has its own target dir), the build job prints `df -h` before the build, and the job timeout is 90 minutes.
- Document the matrix + runbook in the repo docs and record the measured artifact sizes/build times back into `.tmp/research/ReviewedReleaseBuild.md`.

## Acceptance criteria

- [ ] A clean checkout builds all three artifacts with the exact commands above on GitHub-hosted runners (no hand-fixes, no manual vendor edits).
- [ ] Each artifact's `/v1/capabilities` matches its feature set: Linux reports Vulkan + vision + moe-cache + barcode + OCR; Windows/macOS report no Vulkan; no artifact advertises `features.vad` or `features.audio_cpp` in v1.
- [ ] OPEN: the IPADIC dictionary download (`Lindera.dev`, 12,907,073 B) is the ONE remaining build-time network fetch — it happens once per clean build and embeds ~15.05 MB of IPADIC into every artifact (via any-tts -> lindera -> lindera-ipadic, `crates/audio-worker/Cargo.toml:22`). It fails LOUDLY on error (no silent degradation) and is deliberately NOT cached via `LINDERA_DICTIONARIES_PATH`, because an empty dictionary directory silently yields an empty dictionary and Japanese tokenization would degrade silently. There is no ONNX Runtime dist fetch (`cdn.pyke.io`) at all: `ort` is out of every shipped feature set.
- [ ] Every published archive is attached to the GitHub Release together with its own `<archive>.sha256` sidecar (there is no combined `SHA256SUMS` file), and `sha256sum -c <archive>.sha256` passes for each downloaded artifact; the unpacked binary runs `--version` on each OS.
- [ ] The measured binary sizes and per-OS build minutes are written into `.tmp/research/ReviewedReleaseBuild.md` §3 (replacing the estimates).
- [ ] A follow-up ticket exists for `audio-cpp` (audio.cpp `tests/` prune or a vendored `CMakeLists.txt` patch) and for `ort` on Windows/macOS (`lax-feature-matching` + shipping `DirectML.dll`, or building ONNX Runtime from source).

## Notes

- Audit evidence and the full risk list: `.tmp/research/ReviewedReleaseBuild.md`.
- **Release builds are disabled** in `.github/workflows/release.yml` (`build`
  job `if: ${{ false }}`): neither a `v*` tag push nor `workflow_dispatch` can
  compile or publish artifacts until one real runner build is verified. Only the
  `guard` job runs. `scripts/package-release.ts` and its tests stay intact.
- The workflow is CI-only and **unmeasured**: no release build has ever completed
  on a GitHub-hosted runner. The 90-minute timeout, 14 GB runner disk budget,
  `ort` link source, `Lindera.dev` fetch, artifact sizes, and macOS/Windows
  archive byte-reproducibility are unverified; all acceptance boxes stay
  unchecked until real runner builds verify them.
- One build-time network fetch remains in every shipped feature set: the
  `Lindera.dev` IPADIC dictionary (`~12.9 MB`, embedded `~15.05 MB`, once per
  clean target dir). `.tmp/research/ReviewedReleaseBuild.md` §2.1 has the details.
- Finalization is tracked separately from shipping: posting a GitHub Release
  still requires a real runner build of all three matrix rows, size/time
  measurements, and artifact verification.
