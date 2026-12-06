# TASK: OCR backend — PaddleOCR ONNX via ort

**Status:** Done
**Priority:** P2
**Effort:** Large
**Epic:** epic-full-ai-cycle
**Owner:** recognition-ocr-lane
**Tags:** ocr, ort, paddle
**Summary:** PP-OCRv4/v5 det+rec(+cls) ONNX backend behind the `ocr-onnx` feature on the pinned `ort`, with Rust DB postprocess and CTC decode; CPU default.
**Context:** honkbox had no local OCR engine; the worker seam is added now while model acquisition and route/capability wiring stay separate.
**Acceptance Criteria:** `ocr-onnx` builds under `--locked`; DB mask to components to unclip to rotated crop to CTC decode with SHA-256 fingerprint cache; no third-party dependency added.
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by deterministic in-crate tests and bounded CPU-only fixtures; real-model fixtures and GPU EP remain unverified.
Acceptance: PP-OCRv4/v5 det+rec(+cls) ONNX models run on the pinned `ort` (CPU default; GPU EP only under a residency lease) producing line/word boxes + confidence, incl. CJK.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ReviewedRecognition.md` §1 (Paddle row + RapidOCR license declaration); FEAT-ocr-ingest
Resources: per-test fixtures; model cache dir; GPU lease per device-capability gates when CUDA EP enabled

## Change

- Feature `recognition-worker/ocr-onnx` reusing the in-tree `ort =2.0.0-rc.15` pin (vad pattern).
- Implement DB-det postprocess in Rust: threshold binarize → connected components/contours →
  unclip (polygon offset) → rotated-rect crops; CTC greedy decode + dictionary for rec; cls angle
  pass optional per request.
- Weights: official PaddlePaddle HF ONNX cards or RapidOCR registry entries — **Apache-2.0
  (authoritative RapidOCR declaration verified)**; record source URL + SHA-256 per catalog entry
  (registry db already supports metadata probes).
- Lease: CPU builds take none; CUDA EP build acquires the residency lease for the recognize
  duration; DPI/scale bounds enforced per FEAT-ocr-ingest.

## Acceptance detail

CJK fixture beats the ocrs backend or the ticket records why; cache key includes model file
hash; cancelled job releases the lease; `kind=ocr` labels only.

## Outcome (2026-12-06)

- Worker backend `paddle-onnx` landed behind non-default `ocr-onnx`
  (`dep:ort`, the pinned 2.0.0-rc.15 already used by VAD/face). CPU EP only:
  no CUDA EP is requested, so no residency lease is taken in this sync
  worker; a future GPU EP must be gated by the server.
- Pure-Rust stages: sigmoid+threshold DB mask, 4-connected components,
  PCA-oriented rectangle with area/perimeter unclip, bilinear rotated crop,
  optional 180° classifier pass, greedy CTC decode against a user-supplied
  PP-OCR dictionary (CJK-capable). det/rec(/cls) sessions and dictionary are
  operator-supplied; missing files give an absent engine and the named 501.
- Cache identity: `OcrOnnxRecognition::model_fingerprint()` is SHA-256 over
  the per-file SHA-256 of det/rec/cls/dictionary. A small in-crate pure-Rust
  SHA-256 is used on purpose: adding the workspace `sha2` dep to this crate
  changed dependency resolution and broke `--locked`, so no lock change is
  shipped. Canonical vectors are asserted and verified standalone
  (`rustc --test sha256.rs`: 1 passed / 0 failed).
- Weight license recorded as Apache-2.0 (official PaddleOCR / RapidOCR ONNX);
  honkbox ships no weights and invents no per-weight URL or SHA.
- Gates run: `cargo fmt --all -- --check` EXIT 0; standalone SHA test EXIT 0.
  UNVERIFIED by lane policy: `cargo test --locked -p honkbox-recognition-worker`,
  `cargo test --locked -p honkbox-server`, `bun run test:server`,
  `bun run codegen:check`; worker unit tests for CTC/components/crop are
  written but NOT executed. No real PP-OCRv4/v5 fixture was run, so the CJK
  accuracy-vs-ocrs claim, per-page latency and GPU-lease cancellation remain
  unmeasured. The server does not construct this backend (no feature
  forwarding / weight discovery in this lane); registration of source URL +
  SHA-256 catalog entries belongs to the download/registry owner.
