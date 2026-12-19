# FEAT: OCR ingest stage

Status: done (2026-11-20; text-layer-first PDF + pure-Rust ocrs image path,
job/cache/DTOs landed; ocr_ingest + capabilities 293 tests green, codegen
regenerated; PDF raster modes return a named 501 until a licensed renderer)
Priority: P1
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: text-layer-first document ingest producing page text, bounding boxes, confidence, engine version, and a stable cache key; registered as a cancellable job.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/ReviewedFullCycle-OCR.md`
Resources: per-test input files and cache dirs; no shared OCR engine process

## Change

- Detect an existing PDF text layer before OCR; support OCR modes analogous to
  `pdf_aware_layout_regions`, `layout_regions`, `full_page`, and
  replace-broken-text-layer.
- External engine process/service only; no GPL or heavy Python deps in
  `Cargo.lock`. GPU work takes a lease; CPU fallback and DPI/`scale` are bounded.
- Cache by file hash + engine + language + DPI + engine/parser version.
- DTOs in `crates/api-types`: request, page, region/bbox, result metadata;
  regenerate `packages/web-ui/src/gen/`.

## Acceptance detail

Re-running an unchanged file is a cache hit; cancel stops mid-document; outputs
are written atomically into the job bundle. No file names or prompts in metric
labels (`kind=ocr` only).

## Dogfood blockers 2026-12-18 (wave6, read-verified, no gates run)

Read-verified against the worktree on 2026-12-18 by read-only inspection; no
gates, tests, builds, cargo/bun runs, or git commands were run for this section.

- **Blocker: `ocr-ocrs` is non-default.** `crates/server/Cargo.toml:205`
  declares `ocr-ocrs = ["honkbox-recognition-worker/ocr-ocrs"]`; defaults are
  `["vulkan", "llm-vision", "llm-moe-cache", "barcode"]`
  (`crates/server/Cargo.toml:224`), and `ocr-ocrs` only joins via the `release`
  set (`crates/server/Cargo.toml:215`). Enabling it compiles the pure-Rust CPU
  engine `ocrs` 0.14 + `rten` 0.28
  (`crates/recognition-worker/Cargo.toml:15,60-61`; ids/versions at
  `crates/recognition-worker/src/ocr.rs:29-35`); it was kept out of `default`
  because `release` also pulls the heavy CMake `audio-cpp`
  (`crates/server/Cargo.toml:209-210`), so a dogfood build must pass
  `--features ocr-ocrs` explicitly. Without the feature `make_recognition`
  compiles only the barcode/stub arm (`crates/server/src/backends.rs:507-517`);
  `/v1/recognize` answers the named 501 `recognition_kind_unsupported`
  (`crates/server/src/routes/recognition.rs:139-145`) and `/v1/ocr/ingest`
  answers 501 `ocr_engine_unavailable` unless `engine:"tesseract"` (external
  tool) is requested (`crates/server/src/routes/ocr_ingest.rs:144-196`) —
  operator consequence: the default binary has no in-process OCR engine.

- **Blocker: no `ocr` download kind.** `DownloadKind` has only
  `llm|sd|stt|tts|upscaler|asset` (`crates/api-types/src/api/downloads.rs:13-32`)
  and the download manager's `target_dir` match has no OCR arm
  (`crates/server/src/downloads/manager.rs:1445-1460`). Operator consequence:
  OCR weights cannot be fetched via `POST /v1/downloads` into
  `<data_dir>/models/ocr`; files must be placed there manually (or pointed to
  via `HONKBOX_OCR_DIRS`). `kind:"stt"` lands under `models/stt`, which the OCR
  scan never reads.

- **Weight discovery contract (what an operator must place).** Registry scan
  accepts only `.rten` / `.onnx` under an OCR root
  (`crates/registry/src/lib.rs:535`), and `make_recognition` scans
  `RootKind::Ocr` entries (file name lowercased) for first-match prefixes
  `text-detection` (detection) and `text-rec` (recognition)
  (`crates/server/src/backends.rs:625-638`); both models must load or the
  engine is absent (`crates/recognition-worker/src/ocr.rs:52-67`). The managed
  `<data_dir>/models/ocr` root is always appended
  (`crates/server/src/config/roots.rs:27,35`), with
  `HONKBOX_OCR_DIRS` / `HONKBOX_DISCOVERY_OCR_DIRS` overrides
  (`crates/server/src/config/roots.rs:120-121`). Missing weights leave
  `serves(Ocr) == false` and the route answers the named 501
  (`crates/server/src/routes/recognition.rs:113`). Honkbox bundles no weights
  (`crates/server/Cargo.toml:202-204`).

- **Upstream OCR model repository: UNKNOWN.** Searched `docs/`, `.plan/`,
  `crates/registry/`, `crates/server/src/routes/ocr_ingest.rs`,
  `crates/server/src/catalog.json`, `crates/recognition-worker/`, and
  `vendor.manifest.toml` for `ocrs`/`rten`/`text-detection`/`text-rec` and
  GitHub/HuggingFace URLs: no upstream repo or file pair is named anywhere.
  The only upstream fact recorded is the weight license CC-BY-SA-4.0
  (`crates/recognition-worker/src/ocr.rs:3-6`). Operator consequence: the
  source repo/file for a manual OCR weight pair must be sourced externally and
  recorded by the operator, not guessed from repo evidence.

- **Not done this wave, and why:** no download-kind addition and no code
  change. Adding `DownloadKind::Ocr` would require (a) choosing/guessing an
  upstream OCR model repo, which is UNKNOWN in repo evidence, and (b) a DTO
  change in `crates/api-types` that would drift the generated TypeScript in
  `packages/web-ui/src/gen/`, whose regeneration needs a cargo `codegen` run
  forbidden this wave. This section is a read-verified ticket record only.
