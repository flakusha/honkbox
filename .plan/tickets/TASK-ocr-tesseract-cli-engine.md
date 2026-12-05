# TASK: Tesseract CLI engine (external supervisor lane)

Status: in-progress
Priority: P2
Epic: epic-external-tools
Owner: p3-infra-contracts lane
Acceptance: tesseract runs as a supervised external process (per-page args, timeout, RSS/thread caps, cancel, artifact collection) for 100+ language OCR; missing binary → 501 naming the tool.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`
Links: `.tmp/research/master-next-items-while-ash-cooks-2026-11-24.md`; `.tmp/research/next-tickets-implementation-plan-2026-11-22.md`; TASK-external-tool-registry; TASK-process-supervisor; FEAT-ocr-ingest
Resources: per-job temp working dirs; process groups killed in `finally`/drop

## Change

- Register tool `tesseract` in the external-tool registry (startup probe `tesseract --version`,
  cached, refresh on reload); availability reported with version; no workspace linking.
- License note for docs/NOTICE: engine Apache-2.0; Leptonica dependency is **BSD-2-clause-style
  (not GPL — resolves the "libpococr?" concern)**; `tessdata_fast` traineddata Apache-2.0. Nothing
  enters `Cargo.lock`.
- Execution via supervisor: `tesseract <page.png> stdout -l <lang> tsv` (or hOCR) per page; parse
  TSV → regions with word boxes + confidence; deterministic temp dirs; cancel kills the process
  group and releases any lease.
- In-process FFI (`tesseract`/`tesseract-sys`, both MIT) explicitly rejected: in-process C engine
  link violates the external-engine convention.

## Acceptance detail

Cancelled/failed/timeout jobs leave no orphan process, release the lease, and still write log +
sidecar; cache key includes tesseract version + traineddata identity; missing tool surfaces as
501 naming `tesseract`.

## Outcome

written, UNVERIFIED (no build/test by operator order 2026-12-05). Only `rustfmt --edition 2024` ran on the touched files; no cargo, no bun. `Status` is `in-progress`; the acceptance is a claim until the finalization commands below pass.

- Registry: `ToolId::Tesseract` probes `tesseract --version` then `--list-langs` (bounded by `[tools] timeout_secs`) and reports the version, the `ocr` capability and one `lang:<code>` detail per installed traineddata (`crates/external-tools/src/tesseract.rs`, `lib.rs`). New file-only `[tools] tessdata_dir` key (then `TESSDATA_PREFIX`, then conventional dirs) reaches the probe config with `~` expanded. Nothing entered `Cargo.toml`/`Cargo.lock`: `sha2` was already a dependency of the crate.
- Engine: `POST /v1/ocr/ingest` takes `engine: "tesseract"` plus `language` as `+`-joined Tesseract codes (default `eng`, at most 8). One page is one supervised process through the process supervisor: `tesseract page.png stdout -l <langs> --psm 3 tsv`, run in the deterministic per-job dir `honkbox-ocr-tesseract-<job>` under the OS temp dir (owner-only, removed on drop), 120 s wall clock, 2 GiB RSS cap, `min(4, cores)` thread cap through `OMP_THREAD_LIMIT`/`OMP_NUM_THREADS`, 8 MiB output caps, cancel through the job token; the OCR lease rides in the supervisor spec and is released when the child is reaped (`crates/server/src/routes/ocr_tesseract.rs` plans the job; `ocr_tesseract/unix.rs` runs the page, split to stay inside the file budget). `Spec` gained an explicit `env` field (`crates/server/src/supervisor.rs`).
- Route (`crates/server/src/routes/ocr_ingest.rs`): engine selection precedes every gate. Missing, unprobed or broken tool -> 501 `ocr_engine_unavailable` naming `tesseract` with the probe reason; unknown name -> 501 `ocr_engine_unsupported`; non-unix host -> 501 `ocr_tesseract_host_unsupported`; malformed language -> 400 `ocr_tesseract_language_invalid`; uninstalled language -> 501 `ocr_tesseract_language_unavailable`. All five are refused before admission. The engine runs without in-process OCR weights. TSV level-5 rows become regions with boxes AND confidence (`engine.id = "tesseract-cli"`). The cache key carries the engine version plus the sha256 traineddata identity; an unknown identity never reads or writes the cache. Every outcome writes `tesseract.log` and then `ocr_result.json` into the job bundle; an engine failure is a terminal outcome (`engine_note` carries the reason), a cancel kills the process group. PDF input keeps its text-layer path.
- DTOs (`crates/api-types/src/api/recognition.rs`): optional `OcrIngestRequest.engine`, optional `OcrResult.engine_note`; doc fixes on `language`, `OcrRegion.confidence` and `OcrEngineMeta.confidence_support`. Additive: `api_version` stays `v1`.
- Docs and license note: `docs/guide/tesseract-ocr.md` (listed in `docs/README.md`). Engine Apache-2.0; Leptonica BSD-2-clause-style (not GPL); `tessdata_fast` traineddata Apache-2.0; nothing enters `Cargo.lock`, so `NOTICE` gains no row. In-process FFI stays rejected.
- Tests written, not run: `crates/server/tests/ocr_tesseract.rs` (11: the two named 501 families, language validation before admission, the happy path without in-process weights — argv, thread cap, log, work-dir removal — cache identity follow/unknown, cancel with group kill + lease release + log, availability with version, timeout, memory cap, engine failures, and an `#[ignore]` opt-in run of a real `tesseract`); `crates/external-tools/src/tesseract/tests.rs` (version and language parsing, argv, env, TSV, traineddata identity); config round-trip (`config/tests.rs`); tool-list assertions updated (`external-tools/src/tests.rs`, `blender_addons/tests.rs`, `server/tests/capabilities.rs`); `server/tests/supervisor.rs` gained the explicit-environment test.
- Owed regeneration: `bun run codegen` (the OpenAPI document gained `engine`, `engine_note` and new 400/501 descriptions). Nothing under `packages/web-ui/src/gen/` was hand-edited, so `bun run codegen:check` is red until it runs.
- Finalization, in order: `bun scripts/vendor-patches.ts sync`; `cargo test --locked -p honkbox-external-tools`; `cargo test --locked -p honkbox-server --test ocr_tesseract`; `cargo test --locked -p honkbox-server --test ocr_ingest`; `cargo test --locked -p honkbox-server --test supervisor`; `cargo test --locked -p honkbox-server --test capabilities`; `cargo test --locked -p honkbox-api-types`; `cargo clippy --workspace --all-targets -- -D warnings`; `bun run codegen`; `bun run codegen:check`; `bun run test:server`; `bun run docs:check`.
- Known risks: (1) nothing was compiled, so type or borrow errors are possible, most likely in the `#[path]`-included harness `tests/ocr_tesseract.rs` and the `mod unix` runner; (2) the RSS-cap and orphan checks need procfs, like the supervisor tests; (3) no real `tesseract` binary was ever driven — the opt-in test is the evidence gate; (4) `capabilities.recognition.ocr` still describes the in-process backend only; a tesseract-only install reports it `false` while `external_tools.tools` carries the engine.
