# FEAT: v1 release build matrix (per-OS artifacts, feature sets, CI publish)

Status: proposed
Priority: P1
Epic: none
Owner: unassigned
Acceptance: three reproducible release artifacts (linux-x86_64 Vulkan, windows-x86_64 CPU, macos-aarch64 CPU) build from a clean checkout on GitHub-hosted runners, are published on a signed tag with SHA256 sums, and each artifact's `/v1/capabilities` reports exactly the capabilities its compiled feature set contains.
Verification: `bun run check && bun run test`; `bun run codegen:check`; per-OS `cargo build --release --locked -p honkbox-server --features <set>` in a clean checkout; `sha256sum -c SHA256SUMS` on the downloaded artifacts; `honkbox --version` on the unpacked binary.
Links: `.tmp/research/ReviewedReleaseBuild.md` (audit: feature graph, build-complexity inventory, size/time budget, risk list, runbook); `crates/server/Cargo.toml:120-194` (feature → capability mapping); `.github/workflows/ci.yml:359-395` (current build matrix)
Resources: no GPU; CI runners only; per-run cargo target dirs (not shared between OS lanes)

## Change

- Ship a per-OS release matrix instead of one feature set for every OS:
  - `linux-x86_64`: `--no-default-features --features vulkan,llm-vision,llm-moe-cache,barcode,ocr-ocrs` (Vulkan is additive — ggml's CPU backend and the sd-core CPU path stay compiled — so this artifact also serves CPU-only machines).
  - `windows-x86_64` and `macos-aarch64`: `--no-default-features --features llm-vision,llm-moe-cache,barcode,ocr-ocrs` (CPU-only; the CI runner has no `glslc` for a Vulkan build and the Vulkan runtime is not guaranteed on the user's machine).
- Keep `audio-cpp` and `audio-vad` out of the v1 feature sets: the vendored audio.cpp tree fails CMake generate (`tests/` pruned by `vendor.manifest.toml:108` vs `CMakeLists.txt:1407/1409/3622`), and `ort` has no prebuilt ONNX Runtime matching the empty feature set on Windows/macOS (`ort-sys-2.0.0-rc.15/build/download/dist.tsv`). Both drops flip compile-time capability flags; nothing is silently degraded.
- Add a release workflow: tag-triggered build of the three rows above, packaging (`.tar.gz` for linux/macos, `.zip` for windows), SHA256 sums, GitHub Release upload. Signed tags are created and pushed by the user, never by CI.
- Raise the release build timeout above the measured build time and keep the release target dir inside the 14 GB runner disk budget (`CARGO_INCREMENTAL=0`, per-OS lanes in parallel).
- Document the matrix + runbook in the repo docs and record the measured artifact sizes/build times back into `.tmp/research/ReviewedReleaseBuild.md`.

## Acceptance criteria

- [ ] A clean checkout builds all three artifacts with the exact commands above on GitHub-hosted runners (no hand-fixes, no manual vendor edits).
- [ ] Each artifact's `/v1/capabilities` matches its feature set: Linux reports Vulkan + vision + moe-cache + barcode + OCR; Windows/macOS report no Vulkan; no artifact advertises `features.vad` or `features.audio_cpp` in v1.
- [ ] No build step needs a network fetch that is not cached in CI: the IPADIC dictionary download (`Lindera.dev`) and the ONNX Runtime dist (`cdn.pyke.io`) are cached or vendored in the runner cache.
- [ ] `sha256sum -c SHA256SUMS` passes for every published artifact, and the unpacked binary runs `--version` on each OS.
- [ ] The measured binary sizes and per-OS build minutes are written into `.tmp/research/ReviewedReleaseBuild.md` §3 (replacing the estimates).
- [ ] A follow-up ticket exists for `audio-cpp` (audio.cpp `tests/` prune or a vendored `CMakeLists.txt` patch) and for `ort` on Windows/macOS (`lax-feature-matching` + shipping `DirectML.dll`, or building ONNX Runtime from source).

## Notes

- Audit evidence and the full risk list: `.tmp/research/ReviewedReleaseBuild.md`.
- The three blocking defects found by the audit are *not* fixed by this ticket; they are
  tracked as follow-ups and the v1 artifacts are built around them.
