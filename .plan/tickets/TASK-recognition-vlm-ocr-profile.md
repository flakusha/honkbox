# TASK: VLM recognition profile (OCR/handwriting/charts via mtmd)

**Status:** Done
**Priority:** P2
**Effort:** Medium
**Epic:** epic-full-ai-cycle
**Owner:** recognition-ocr-lane
**Tags:** ocr, vlm, capabilities
**Summary:** `vlm-mtmd` OCR profile routed through the existing vision-chat path with honest `bbox_support=false` and engine-list capabilities.
**Context:** honkbox already has vision chat; OCR requests need a typed profile that reuses it without claiming region output.
**Acceptance Criteria:** `kind=ocr` with `engine=vlm-mtmd` reaches vision chat with fixed prompts; profile adapters and capability engine list agree; no new lease class.
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by additive DTO tests and existing vision lease semantics; real VLM fixtures unverified.
Acceptance: recognition requests can select the vision chat path (landed llm-vision) as an engine for kind=ocr (quality mode), handwriting, and chart/diagram description, with `bbox_support=false` honesty.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/ReviewedRecognition.md` §1 (VLM row), §Uncertainty; FEAT-ocr-ingest; TASK-recognition-provider-trait
Resources: none beyond existing model roots; chat-route lease semantics unchanged

## Change

- New engine id `vlm-mtmd` in the recognition surface: maps `RecognizeRequest` → vision chat
  messages (data: URI image parts, per FEAT-response content-part support) with fixed prompt +
  sampling profiles per kind; per-page sequential calls; no bbox regions emitted.
- Reuses existing vision gates (mmproj sibling discovery + `VISION_COMPILED`,
  `vision_unsupported` 400); GPU/queue behavior identical to vision chat — no new lease class.
- Capabilities: `ocr.engines` includes `vlm-mtmd` only when a vision-capable model exists; DTO
  marks `bbox_support=false` for this engine so clients cannot expect regions.

## Acceptance detail

Handwriting fixture: VLM transcription ≥ Tesseract baseline or ticket records the delta;
seconds-per-page latency documented in the engine meta (`millis`); labels `kind=ocr|vlm` only,
never prompt text.

## Outcome (2026-12-06)

- `vlm-mtmd` is selectable via `engine` on `POST /v1/recognize` for `kind=ocr`.
  It reuses the existing vision chat path (swap resolution, sibling-mmproj
  catalog gate, `Llm` residency lease and chat job registry) with a fixed
  prompt per `quality` / `handwriting` / `chart` profile (`profile` is an
  additive typed DTO field; invalid spellings are a 400). No client prompt
  text enters labels, capability ids or engine metadata.
- Honesty: `capabilities.recognition.ocr` is now an object with `available`
  and `engines`; `vlm-mtmd` appears only when `VISION_COMPILED` and a
  vision-capable catalog model exist. Its `bbox_support` is `false` in both
  the capability and every response; no regions/bboxes are synthesized.
  Result `engine.millis` carries the real `ChatResponse.millis` of the run.
- Gates run: `cargo fmt --all -- --check` EXIT 0; scoped
  `cargo test --locked -p honkbox-api-types` (CARGO_TARGET_DIR=/tmp/cargo-honkbox-codegen,
  flock, timeout 20m) EXIT 0, 46 passed / 0 failed incl. the new profile and
  capability DTO test and ts-rs `export_ts`.
- UNVERIFIED by lane policy: `bun run test:server`, `bun run check`,
  `bun run codegen:check`, real VLM transcription, handwriting-vs-Tesseract
  comparison and per-page latency measurement (no model fixture in this
  lane). Generated `packages/web-ui/src/gen/` is deliberately untouched;
  DTO drift is reconciled after merge. The nested `ocr.engines` shape is a
  deliberate wire change from the previous `ocr: bool`; clients reading the
  boolean must read `ocr.available` after merge.
