# FEAT: llama-cpp-sys link-source env var

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; reconciled on master 63f9cce9)
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `HONKBOX_LLAMA_LINK_SOURCE` is the only new input: unset or `vendor` keeps today's vendored static build unchanged; `pinned:<absolute-dir>` and `system:<absolute-prefix>` are accepted only after the identity contract in `TASK-llama-cpp-sys-prebuilt-identity-manifest.md` passes. Implemented as one `vendor_patches/` patch to `vendor/llama-cpp-sys-4-0.12.0/build.rs` plus its `vendor.manifest.toml` entry — never an edit to `vendor/` itself. Any missing/relative path, unknown value, failed validation or failed prebuilt download exits with a named error; no silent fallback to source compile and no bypass of the patch-staging guard for unverified inputs. No Cargo feature, no `Cargo.toml`/`Cargo.lock`/`.cargo/config.toml` change, no new dependency.
Verification: `bun scripts/vendor-patches.ts sync --dry-run`; `cargo test --locked -p honkbox-llm-worker` (default and `--no-default-features`); `bun scripts/check-default-link.ts`; fixtures and attribution gates in `TASK-llama-cpp-sys-link-source-gates.md`.
Links: `vendor/llama-cpp-sys-4-0.12.0/build.rs:456-484,1065-1126,1971-1988,2281-2286,2610-2627,2877-2936,2905-2936,3164-3167,3416-3510,3696,3723-3753`; `vendor/llama-cpp-sys-4-0.12.0/prebuilt_download.rs:63-77`; `.cargo/config.toml:1-11`; `vendor.manifest.toml:41-64`; `vendor_patches/1000-llama-cpp-sys-4-vendor-hash-link.patch`; `scripts/vendor-patches.ts:381-443,607-627`
Sources: `.tmp/research/llama-cpp-sys-linkage-options-2026-12-05.md` §§1.1-1.3, 2 rows A/C, 3; `.tmp/research/llama-cpp-sys-system-lib-feasibility-2026-12-05.md` §§0, 3.1-3.4, 6.1-6.4
Resources: pinned 0.12.0 tarball + existing `vendor_patches/` sync; no prebuilt artifact exists today, so only `vendor` is runnable end-to-end.

## Scope

- Read the variable with `env::var` and register `cargo:rerun-if-env-changed` near the existing prebuilt-dir resolution (`build.rs:1971-1988`). `vendor` takes the current source path untouched: same tarball, three staged source patches (`:456-484`), `1000` build.rs patch, CMake flags (`:3164-3167`) and static link kind (`:3696`), so its build inputs remain byte-for-byte equivalent to today's.
- Replace the unconditional `stage_active_patches`/`staged_any` panic at `:2884-2903` with an identity check, not a deletion: `pinned:`/`system:` call the shared manifest verifier and proceed only on success; `vendor` and unverified inputs keep the existing guard. Reuse the crate's prebuilt search/link path (`:2905-2936`) instead of adding a parallel CMake path.
- Keep bindgen headers and compiled shims from the pinned tree (`:2610-2627`, `:1065-1126`); take link kind from the validated manifest rather than inferring it from `LLAMA_PREBUILT_SHARED` (`:2908-2910`), and check backend flags (`:3416-3510`) plus the mtmd `vendor-hash` link fix (`:3723-3753`) against the manifest before accepting a prebuilt set.
- Replace the `prebuilt` feature's silent source fallback (`:2895-2900`, `prebuilt_download.rs:63-77`) on the honkbox path with a named build error. Emit one build-script line with the chosen mode and resolved identity so release metadata can record it; no workflow edit.
- Land as `vendor_patches/<seq>-llama-cpp-sys-4-link-source.patch` with a manifest entry and provenance header, following `TASK-vendor-patch-stack-layering-kld-gate.md`.

## Non-goals

- Distro, vcpkg or Homebrew libraries as-is: none matches the patched `1.0.0-dev`/`1c2adc75f` ABI or patch identity (research B §§2.2, 6.5). No system-package build, install or distribution work.
- `dlopen`/`LoadLibrary` of a full libllama, a new `unsafe` FFI layer or a `libloading` dependency (the workspace forbids `unsafe_code`, `Cargo.toml:81-83`); the ggml backend `api_version` check is a different layer, not an identity proof (research A row D, B §§3.3-3.4).
- Validation-free system switch, Cargo feature, `auto` mode, PATH probing, pkg-config probing, silent fallback, C++ rebuild benchmark, KLD/t/s gate, vendor rev bump, lockfile change, direct `vendor/` edit, CI env or release-workflow change, and whisper/sd.cpp/audio.cpp lanes.

## Verification Notes (2026-12-06)

- Landed as `vendor_patches/1200-llama-cpp-sys-4-link-source.patch:38,61-93,149-446` (new `vendor/llama-cpp-sys-4-0.12.0/src/link_source.rs`) plus `vendor.manifest.toml:64`. The `vendor` path is unchanged; `pinned:`/`system:` require the identity contract and the old silent source fallback is a named failure (`:50-93`).
- Finalize evidence: `.tmp/giwt/runs/20261205T140828-2385869-finalize/meta.json:16-20` (merge `4ae899f`, exit 0) and its `check.log:84` (`bun run check` 13-gate chain). No prebuilt artifact exists; no external-mode success claim.
- `bun scripts/vendor-patches.ts sync --dry-run` on this checkout refuses the local gitignored vendor scratch (CRLF audio build.rs plus unconverged sd/llama patches); no `vendor/` file was edited here.