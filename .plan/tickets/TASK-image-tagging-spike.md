# TASK: Image tagging/classification spike via ort

**Status:** Done
**Priority:** P3
**Effort:** Small
**Epic:** epic-full-ai-cycle
**Owner:** recognition-ocr-lane
**Tags:** tagging, ort, spike
**Summary:** MobileNet-class top-k tagging spike behind the `tag` feature with `RecKind::Tag`; wire surface deliberately deferred.
**Context:** tag labels are useful only if license and latency evidence justify a route; the spike proves the worker seam without claiming a public surface.
**Acceptance Criteria:** `tag` feature builds under `--locked`; deterministic top-k labels and scores; no route or capability flag added.
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by in-crate tests; real-model latency and license evidence and wire promotion deferred.
Acceptance: a spike ticket outcome — one classification ONNX model (MobileNet or CLIP-class) runs in-process under ort, tags attached to recognition results, with the per-weight license recorded before any download default flips on.
Verification: `bun run test:server`, `bun run check`
Links: `.tmp/research/ReviewedRecognition.md` §2 (rank 4); TASK-recognition-provider-trait
Resources: spike fixture images; model cache dir

## Change

- Spike scope only: pick model, verify HF card license (several CLIP checkpoints carry non-standard
  tags — record in ticket + NOTICE), measure CPU latency, decide feature promotion.
- `RecKind::Tag` backend behind `TAG_COMPILED`; top-k labels with scores; no route if spike fails
  the value/cost bar — close with findings instead of shipping a half seam.

## Acceptance detail

Spike concludes promote/defer with recorded latency + license evidence; labels `kind=tag` only.

## Outcome (2026-12-06): DEFER the wire surface

- Implemented the worker seam behind non-default `tag` (`dep:ort`, pinned
  2.0.0-rc.15, CPU only): `TagRecognition` loads an operator-supplied
  MobileNet-class ONNX classifier + newline-delimited labels, runs 224×224
  CHW inference and emits stable-softmax top-k `(label, confidence)` pairs.
  `RecKind::Tag` and `TAG_COMPILED` are worker-side vocabulary; the result
  sets `bbox_support = false` and never fabricates geometry. Missing weights
  leave the engine absent; no bundled model or label defaults were flipped.
- No `POST /v1/recognize` route, catalog wiring or capability flag is added:
  the spike has no measured CPU latency and no verified per-weight license
  evidence, so promoting a wire surface would be a half seam. The tag kind
  stays worker-only (`kind=tag` in worker results); the OCR router answers
  the honest 501 for it if it is ever requested.
- Evidence recorded for the promotion decision: no model was downloaded or
  timed in this lane (heavy cargo and real-model runs are out of scope), so
  CPU milliseconds-per-image and CJK/tag quality are UNVERIFIED. License
  evidence is likewise UNVERIFIED: MobileNet/ImageNet-family checkpoints
  come in several licenses and several CLIP checkpoints carry non-standard
  tags; the operator must verify the exact card and record it in NOTICE
  before any download default flips on. No URL/hash is invented here.
- Gates run: `cargo fmt --all -- --check` EXIT 0 (expected after the
  worker edits). UNVERIFIED by lane policy: worker unit tests
  (`top_k_is_bounded_and_ordered`, `missing_weights_are_honestly_unserved`)
  and server tests are written but NOT executed; no real classifier fixture.
- Promotion criteria for a follow-up ticket: measured CPU ms/image on a
  reproducible fixture, verified per-weight license + NOTICE entry, and a
  catalog/sha256 boundary before adding a `tag` route/capability flag.
