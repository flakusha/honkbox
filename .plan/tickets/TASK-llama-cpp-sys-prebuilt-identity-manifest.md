# TASK: Define the llama-cpp-sys prebuilt identity manifest

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; contract implemented in patch 1200)
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: a manifest schema and verification contract — not an artifact — for a prebuilt llama-cpp archive: `schema_version`, `source_rev` (`1c2adc75f6`/`b12388`) plus version `1.0.0-dev`, sha256 of each of the three always-staged source patches (`0003-exact-speculative-state`, `0004-exact-decode-lifecycle-hooks`, `0005-fail-closed-eagle3-process`), `target_triple`, `library_kind` (static/shared) with the required `libllama`/`libllama-common`/`libmtmd`/`libggml*` asset names, per-artifact checksums, ABI sentinel `llama_cpp_rs_decode_hooks_abi_v1`, and backend flags (`GGML_VULKAN`, `mtmd`, `rpc`, `openmp`) checked against the requested Cargo features. The verifier rejects a missing, relative or mismatched field with a named error; `pinned:` and `system:` cannot be accepted without it. Today no such artifact exists: this ticket is the contract consumed by `FEAT-llama-cpp-sys-link-source.md`, not a request to build or publish a system package.
Verification: fixture-driven validator test (cases in `TASK-llama-cpp-sys-link-source-gates.md`); `cargo test --locked -p honkbox-llm-worker`; `bun scripts/vendor-patches.ts sync --dry-run`.
Links: `vendor/llama-cpp-sys-4-0.12.0/build.rs:456-484,1971-1988,2610-2760,2877-2936`; `vendor/llama-cpp-sys-4-0.12.0/patches/0004-exact-decode-lifecycle-hooks.patch:9-36,44-101`; `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/CMakeLists.txt:5-23`; `vendor.manifest.toml:41-64`; `vendor_patches/1000-llama-cpp-sys-4-vendor-hash-link.patch`; `TASK-vendor-llama-cpp-sys-bump-0.12.0.md`
Sources: `.tmp/research/llama-cpp-sys-linkage-options-2026-12-05.md` §§1.2, 2 rows C/D, 3; `.tmp/research/llama-cpp-sys-system-lib-feasibility-2026-12-05.md` §§0, 2.2, 3.1-3.3, 4.3, 6.1-6.3
Resources: a line-oriented `key=value` manifest parsed with `std` only (no new build-dependency); the crate's existing shim compile path for the link-time sentinel check.

## Scope

- Define a fixed, line-oriented key set parsed in the patched build script with `std` only; reject unknown keys, duplicate keys and missing fields. The manifest lives beside the prebuilt directory, never under `vendor/`, and is excluded from the artifact checksums.
- Pin identity fields to what the vendored tree actually stages: `1c2adc75f6`/`b12388` and `1.0.0-dev` from `vendor.manifest.toml:41-64` and `llama.cpp/CMakeLists.txt:5-23`; the three patch sha256s from `build.rs:456-484`. The `1000` build.rs patch stays pinned by `vendor.manifest.toml`; do not fold it into the three source-patch hashes.
- Require the sentinel field `llama_cpp_rs_decode_hooks_abi_v1` (declared by `0004…patch:9-36`) and wire a shim reference to it so an unpatched library fails at link time — the patch already documents that guard; no runtime `dlsym`/`dlopen`.
- Require per-artifact sha256 over the concrete asset set for the target triple; verify link kind and backend flags against the requested features before the crate emits `rustc-link-lib` (`build.rs:2905-2936`, `:3416-3510`). GGML_BACKEND_API_VERSION 3 is not a substitute: it checks backend modules only (`ggml-backend-impl.h:11,252`).
- `system:<absolute-prefix>` must carry the same manifest and the operator's explicit opt-in; there is no path that skips field checks. A future policy accepting a different identity needs its own ticket.

## Non-goals

- Building, packaging, publishing or installing a prebuilt archive or system library; no distro/vcpkg/Homebrew version accepted as-is (research B §§2.2, 6.5).
- `dlopen`/`LoadLibrary` of full libllama, a new FFI/symbol table, or treating the ggml backend `api_version` check as an ABI guarantee for the C API.
- Vendor rev or tarball sha256 change, patch-stack edit, lockfile change, license-policy/NOTICE rewrite, benchmark, KLD/t/s measurement, or CI/release-workflow change. Attribution gates are tracked in `TASK-llama-cpp-sys-link-source-gates.md`.

## Verification Notes (2026-12-06)

- Implemented in `vendor_patches/1200-llama-cpp-sys-4-link-source.patch:149-446` as a std-only key=value verifier: required keys, pinned rev `1c2adc75f6`/`b12388`, three source-patch SHA-256s, `abi_sentinel=llama_cpp_rs_decode_hooks_abi_v1`, `library_kind`, per-asset checksums and feature-checked backend flags; unknown/duplicate/missing/mismatched fields produce named errors (`:296-439`).
- Negative fixtures are unit tests in that patch (`:662-694`, wrong/missing ABI sentinel and wrong patch hash); the full gate run remains tracked in `TASK-llama-cpp-sys-link-source-gates.md`.
- Finalize `bun run check` exit 0: `.tmp/giwt/runs/20261205T140828-2385869-finalize/meta.json:20`. No archive or system package was produced.