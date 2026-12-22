# Repository Guidelines

## Project Overview

`honkbox` — local-first generative studio in Rust: Stable-Diffusion image generation, LLM chat, Whisper STT / Kokoro TTS, and recognition behind a single Salvo HTTP server with an embedded Bun/Vite web UI. Vulkan-first with CPU fallback, backed by a vendored `diffusion-rs` (stable-diffusion.cpp FFI) plus an opt-in direct-Vulkan Ash backend. `salvo_app::router()` serves all traffic; `salvo_routes/` mounts the shared handlers in `routes/`. Design record lives in `.tmp/research/Reviewed*.md` and `.plan/` — read before architecture changes. License: AGPL-3.0-or-later (REUSE.toml; GPL-family dependencies banned via `deny.toml`).

## Architecture & Data Flow

```
CLI (clap) / HTTP (salvo; shared handlers in routes/)
  → config::load                    crates/server/src/config.rs   (one data_dir knob: --data-dir > HONKBOX_DATA_DIR > [core] data_dir > $XDG_STATE_HOME/honkbox; config at <data_dir>/honkbox.toml → HONKBOX_* env)
  → registry::scan_roots             crates/registry/src/lib.rs    (model-dir scan; slugs llm:<rel> / comfy:<rel>)
  → residency::global().try_reserve  crates/residency/src/lib.rs   (process-wide single GPU slot, RAII Lease)
  → dyn SdPipeline                   crates/sd-core/src/lib.rs:479  (StubPipeline | SdCppPipeline via diffusion-rs)
  → encode_image → jobs::write_bundle crates/server/src/jobs.rs    (<data_dir>/jobs/<ulid>/, .part + fsync + rename)
```

- **Trait-seam DI is the core pattern**: everything above the pipeline codes against `SdPipeline` (`generate`/`backend_id`); the server swaps constructors in `backends::make_sd` and `main.rs::generate`. Backend features forward `server/vulkan → sd-core/vulkan`; `ash-*` features gate the opt-in direct-Vulkan backend in `crates/ash-backend` (device, kernels, checkpoint/tokenizer decoding and partial diffusion stages). The default SD path stays `SdCppPipeline`.
- TS types flow one way: `crates/api-types` (serde + ts-rs + utoipa) → generated `packages/web-ui/src/gen/` (never hand-edit); the Salvo router's separate `salvo::oapi` document is built in `server/src/salvo_version.rs`. CI gates drift via `bun run codegen:check` (runs the server `codegen` subcommand).

## Key Directories

| Path | Purpose |
|---|---|
| `crates/server` (`honkbox-server`) | Only binary (`bin` name `honkbox`, shell alias `hbx` documented in README): main.rs (clap + Salvo assembly), salvo_app.rs, salvo_routes/, salvo_middleware.rs, salvo_support.rs, salvo_version.rs, routes.rs (shared handlers), metrics.rs, config.rs, jobs.rs, logging.rs, downloads.rs (`/v1/downloads` supervisor: `.part` + resume + cancel into `<data_dir>/models`) |
| `crates/sd-core` | Diffusion pipeline trait + Stub/SdCpp impls |
| `crates/registry` | Model-dir scanner (std + serde; serde_json for GGUF/safetensors headers; bundled SQLite cache is built; hf-hub is not) |
| `crates/residency` | GPU-slot ledger (`LazyLock` global, `Mutex` slot, RAII) |
| `crates/api-types` | DTOs shared Rust↔TS via ts-rs codegen |
| `crates/llm-worker`, `crates/audio-worker` | llama.cpp chat, Whisper STT, Kokoro TTS, VAD, optional audio.cpp engine |
| `crates/recognition-worker` | Barcode + OCR pipelines (optional face detection) behind `POST /v1/recognize` |
| `crates/external-tools` | Blender/ComfyUI probe-once registry; server reports it at `GET /v1/external-tools` and in `Capabilities` |
| `packages/web-ui` | Bun/Vite frontend; `src/gen/` is generated |
| `scripts/` | Bun helpers: `dev.ts` (Vite :5173 + cargo-watch :8080), `vendor-patches.ts` (fetches `vendor/` from `vendor.manifest.toml` pins, then applies the `vendor_patches/` stack), `codegen-openapi-check.ts`, `cleanup-cargo-targets.ts` (dry-run prune of idle Cargo target dirs) |
| `vendor/` | Fetched scratch (gitignored, never committed) — run `bun scripts/vendor-patches.ts sync` before any cargo command; edit only via `vendor_patches/` + `vendor.manifest.toml` |
| `.tmp/research/Reviewed*.md` | Canonical design docs (~25) |

## Development Commands

```bash
bun run dev            # Vite + cargo-watch server together
bun run check          # hooks, dprint, oxlint, padding, tsc, clippy, gpu-slot/job-journal/ash audits, codegen, NOTICE, API+docs checks
bun run test           # bun test --isolate (scripts+packages) && cargo test --workspace --locked && test:no-vulkan
bun run ci             # check + test + build (full local gate)
bun run lint:rs        # cargo clippy --workspace --all-targets -- -D warnings
bun run deny           # cargo deny check licenses bans advisories
bun run spdx           # reuse lint
cargo run -p honkbox-server -- serve --dev   # server alone; codegen/models show subcommands too
```

Linux native deps (CI parity): `cmake clang libvulkan-dev glslang-tools glslc spirv-headers` (`glslc` is shaderc: every ggml tree resolves it through `find_package(Vulkan COMPONENTS glslc REQUIRED)`, and `glslangValidator` alone does not satisfy a Vulkan build); `LIBCLANG_PATH` is supplied by default through the package-script wrapper (`bun scripts/cargo.ts` probes the newest libclang across known roots, multi-OS — see `scripts/lib/llvm.ts`); export it only to override the probe.

## Code Conventions & Common Patterns

- **Safety**: workspace-wide `unsafe_code = "forbid"`; clippy `all + pedantic`, warnings denied in CI.
- **Errors**: hand-rolled enums with `Display` + `Error` (e.g. `SdError`, residency `Busy`); CLI paths return `Result<_, String>` + exit(1). No anyhow/thiserror.
- **Async**: the compute workers (`crates/llm-worker`, `crates/audio-worker`, `crates/recognition-worker`) stay deliberately sync. Crates that are async by nature may use tokio directly (workspace pin: macros + rt-multi-thread) — `crates/server`, and async registry/probe crates such as `crates/external-tools` (HTTP client + subprocess probes). Blocking work inside an async fn goes on `tokio::task::spawn_blocking`.
- **State**: `LazyLock` global singletons (residency); Salvo injects config via `affix_state`, handlers read it through `salvo_support::config`.
- **Formatting**: dprint (width 100, double quotes) for TS/JSON; `cargo fmt` for Rust; TS strict + `noUncheckedIndexedAccess` + `verbatimModuleSyntax`; oxlint correctness=error.
- **Stub discipline**: check code before trusting scope labels; registry SQLite, workers, and `.plan/` are implemented, while some Ash diffusion stages, external-tool integrations, and opt-in features remain partial or feature-gated.

## Important Files

- `Cargo.toml` — workspace (edition 2024, resolver 3, `crates/*`), pins `diffusion-rs ="=0.1.20"` via `[patch.crates-io]` → `vendor/`
- `package.json` — all Bun scripts (single entry point for dev/QA commands)
- `rust-toolchain.toml` — Rust 1.99.0 (minimal profile + clippy/rustfmt/rust-analyzer)
- `crates/sd-core/src/lib.rs:479` — `SdPipeline` trait (the seam)
- `crates/server/src/main.rs` — CLI, pipeline construction, and Salvo server assembly (`serve` at 662)
- `crates/server/src/salvo_app.rs` — production router; `salvo_routes/` mounts the shared handlers in `routes/`
- `vendor.manifest.toml` — fetch pins (full-SHA revs) + ordered vendor patch stack
- `.github/workflows/ci.yml` — gate job list; release build requires all gates green

## Runtime/Tooling Preferences

- **Bun ≥1.4.4 only** for JS (no Node/npm/yarn); `bun install --frozen-lockfile` in CI.
- Rust via `rust-toolchain.toml` (rustup-managed); standard builds MUST pass `--locked` (build, test, run, clippy) — Cargo.lock is the dep contract, unlocked builds risk silent drift. Toolchain skew caveat: a local non-rustup toolchain (e.g. clippy 1.100 vs the pinned 1.99.0 in `rust-toolchain.toml`) can report lints CI's pinned clippy does not (and vice versa) — triage local-only diagnostics against the pinned toolchain before treating them as code debt.
- **Cargo target dir**: default is Cargo's own `target/` in the current worktree. Cargo supports a separate build dir per worktree natively via `CARGO_TARGET_DIR` (or `target-dir` in `.cargo/config.toml`) — opt in per command, e.g. `CARGO_TARGET_DIR=/tmp/honkbox/cargo-<lane> cargo test --locked ...` (CI and some scripts default to `/tmp/honkbox/cargo`, but the cargo wrapper `scripts/cargo.ts` sets no target dir and `scripts/dev.ts` spawns bare cargo, so a bare cargo invocation still uses `./target` unless `CARGO_TARGET_DIR` is set; old `/tmp/cargo-honkbox*` dirs are legacy, no longer created by default). Side folders and shared caches still require operator approval; never use `.tmp/` (multi-GB builds bloat worktree scratch shared with sibling lanes). Prune stale dirs with `bun run clean:targets` (dry-run) or `bun run clean:targets:apply` (deletes Cargo target dirs idle >24h); pass explicit paths to cover other worktrees.
- **Machine temp root**: every scratch path the app writes lives under one root — `honkbox_residency::tmp_root()` (`crates/residency/src/tmp.rs`): `$HONKBOX_TMP_ROOT` (non-blank) → `$LOOP_LORE_TMP_ROOT` (non-blank) → the process temp dir, always with the `honkbox` app folder below it, so nothing lands bare in `/tmp`. Buckets are `<root>/<subsystem>`: `scratch_dir()` for a unique private leaf (parents `0700`, fail-if-exists leaf), `bucket_dir()` for a shared file bucket. Builds match with `CARGO_TARGET_DIR=/tmp/honkbox/cargo[-<lane>]` (still opt-in per command for bare cargo: `scripts/cargo.ts` sets no `CARGO_TARGET_DIR` and `scripts/dev.ts` spawns bare cargo, while CI and some scripts use `/tmp/honkbox/cargo`). Never point `$LOOP_LORE_TMP_ROOT` at `<base>/loop-lore`: honkbox would resolve `<base>/loop-lore/honkbox`, exactly where loop-lore's own `appTmpRoot("honkbox")` lands when loop-lore resolves `<base>`.
- **LLVM**: `scripts/lib/llvm.ts` (behind `scripts/cargo.ts`) probes newest libclang across multi-OS roots and sets `LIBCLANG_PATH` by default; a preset `LIBCLANG_PATH` wins (23 as of 2026-11-24 — re-verify with `clang --version`, never hardcode the pin); one version across all lanes, since mixed versions (20 vs 22 seen) force bindgen/`-sys` rebuilds and inflate every target dir.
- **Effective file budget** (opt-in, mirroring `../loop-lore`): 250 code lines default / 300 ceiling; blank and comment-only lines are free, `// size-allow: N` in the first 512 chars overrides, generated + test files exempt. `bun run lint:padding` enforces a blank line after every multiline TS statement (`--fix` / path arguments supported) and is part of `bun run check`; `bun run size` reports, `bun run size:strict` fails, and both size gates stay opt-in because existing files exceed the budgets.

## Build environment (operator-mandated 2026-11-24)

- **Default cargo target folder**: Cargo's own `target/` in the worktree unless
 a per-worktree `CARGO_TARGET_DIR` is opted into as above. Speedup side folders
 (alternate target dirs, sccache, shared caches) still require user confirmation
 first. The `LLVM` bullet above picks the toolchain; `--locked`, the default
 target dir, and the `.tmp/` build ban otherwise stand.
- **Vulkan shader builds**: each ggml tree (llama.cpp, whisper.cpp, stable-diffusion.cpp) runs one `vulkan-shaders-gen` process per `.comp` source with up to `min(16, nproc)` `glslc` children (~65-85 MB RSS each), multiplied by the build tool's parallelism and by every lane building at the time; on a 32-core host a `glslc` process invoked the OOM killer while 178 `glslc` (9.7 GB) and 30 generators were alive (2026-11-28 23:39). `bun scripts/vendor-patches.ts sync` therefore stages `scripts/glslc-limit/glslc` into `.cargo/glslc-limit/` (Linux only) and `.cargo/config.toml` puts that directory first in `CMAKE_PROGRAM_PATH`, so CMake resolves `glslc` to a wrapper holding one of N per-user kernel `flock` slots for the compiler's lifetime. `HONKBOX_GLSLC_JOBS` sets N (default `min(16, online CPUs)`, `0` disables the limit). CMake resolves the compiler once per build dir, so an already-configured `-sys` crate keeps its cached `glslc` until its build dir is recreated (`cargo clean -p <crate>`); a CMake cache naming a deleted worktree's `.cargo/glslc-limit/glslc` needs the same cure.
- Pre-commit hooks in `.githooks/` — activate with `bun run hooks:install`, verify with `bun run hooks:check`. Staged gates: dprint fmt + restage (TS/JSON), oxlint (TS), workspace `cargo fmt --all -- --check` (Rust), `sh -n` (shell), partial-staging guard, hook self-check. Generated files are not blocked here; `codegen:check` in CI catches drift. Markdown is intentionally NOT dprint-gated.
- Planning tooling is active: `.plan/` tickets (`TASK|FEAT|BUG-<slug>.md` + `Status/Priority/Epic` headers), epics, and giwt worktrees. Generated `.plan/` artifacts (`epics-index.md`, `feature-matrix.md`, `interconnect.{md,json}`, `code-map.json`, `tickets/index.json{,.stamp}`) are gitignored: regenerate locally with `giwt sync`/`giwt plan`, never commit them; edit only the hand-authored tickets and epics.

## Testing & QA

- Rust: inline `#[cfg(test)]` modules per crate + integration tests `crates/server/tests/{health,models,metrics,cancel,downloads,swap}.rs` (Salvo `TestServer`; use `#[path = "../src/routes.rs"]` + `#[path = "../src/metrics.rs"]` since server is bin-only).
- TS: `bun test --isolate --pass-with-no-tests`; `scripts/pre-commit-hook.test.ts` exercises the `.githooks/pre-commit` hook with per-test shims.
- Per-crate: `bun run test:core|test:server|test:registry|…` (each `cargo test --locked -p honkbox-<crate>`).
- CI matrix: `test-rs` 3-OS (Linux Vulkan default features; Windows/macOS `--no-default-features` CPU-only) + `lavapipe` CPU-Vulkan smoke + lcov coverage (collected, **no threshold gate**).
- Parity harness: `crates/sd-core/tests/parity.rs` — structural backend agreement (PNG magic + decode, exact dimensions, `MAX_EDGE` cap, stub seed determinism; byte-level cross-backend equality is impossible without GPU determinism and is NOT asserted). Default runs skip the real backend; `bun run test:parity` (`-- --include-ignored`) exercises `SdCppPipeline` and needs `HONKBOX_PARITY_MODEL=path` to a local single-file checkpoint (no model download in CI; ci.yml untouched — the gap stays opt-in locally).
- License gates: `deny.toml`/`about.toml` (permissive + MPL-2.0 + GPL-3/LGPL/AGPL-or-later family allowed; GPL-2.0-only, LGPL-2.1-only, AGPL-3.0-only and SSPL/Elastic/BUSL/NC denied by omission — 2026-12-10 Option A), `reuse lint`, `cargo about generate about.hbs -o NOTICE`, Bun-side `bun run audit:licenses:bun`; `doc` job runs `RUSTDOCFLAGS=-D warnings`.
