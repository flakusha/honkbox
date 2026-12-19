# TASK: Caption/alt-text output for generated images

Status: in progress
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: an image-ops-style caption operation can describe an image through
the existing VLM route, writes a bounded `description` into the job bundle and
is exposed as an additive status/bundle field for consumers to store as
accessible alt text.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run lint:rs`.
Links: `.tmp/research/content-experience-gaps-2026-11-20.md` §2 G4,
`TASK-recognition-vlm-ocr-profile.md`, `FEAT-ocr-ingest.md`.
Resources: per-test temp dir; no fixed port.

## Change

- Reuse the VLM/ocr seam; no new captioner dependency or model download.
- Keep caption generation separate from image tagging so either can run alone,
  but allow one model load when both are requested.
- Add the sidecar field without changing existing bundle consumers.

## Non-goals

Perceptual hashing, consumer asset DB schema, model-assisted caption training.

## Outcome

- Still unmet: the captioner is the offline stub only - no VLM-backed implementation exists behind the `Captioner` seam (read-verified 2026-12-18: the handler instantiates `StubCaptioner` at `crates/server/src/routes/image_caption.rs:85`), so "describe an image through the existing VLM route" is not satisfied by a real model. `caption.json` is a standalone sidecar in the job dir, not a field of the generation bundle record/status DTO (the `description` field lives only in `ImageCaptionResponse`, `crates/api-types/src/api/images.rs:689-704`; `crates/server/src/jobs.rs` has no description field). CORRECTED 2026-12-18: the route path IS in the `metrics.rs` route table (`/v1/images/caption`, `crates/server/src/metrics.rs:110`), so route-label attribution is not open anymore — the open remainder is the VLM-backed model path and the bundle/status field projection (the latter spans api-types DTO + gen regen, out of this lane).

written, UNVERIFIED (no build/test by operator order).

- Added `crates/server/src/caption_sidecar.rs` (`Captioner` trait, offline `StubCaptioner`, `bound_description` capping at 512 chars, atomic `write_caption_sidecar`, additive `read_caption_sidecar`) and declared it in `crates/server/src/main.rs`.
- Added `crates/server/tests/caption_alt_text.rs` covering atomic sidecar write/read, truncation bounds, and empty-input rejections.
- Finalization commands: `cargo test --locked -p honkbox-server --test caption_alt_text`, `bun run test:server`, `bun run codegen:check`, `bun run lint:rs`.
- Wired end-to-end HTTP `POST /v1/images/caption` (`ImageCaptionRequest` / `ImageCaptionResponse` in `crates/api-types/src/api/images.rs`, handler in `crates/server/src/routes/image_caption.rs`, OpenAPI registration in `crates/server/src/routes/openapi.rs`, Salvo mount in `crates/server/src/salvo_routes/generation.rs`, and `TestServer` HTTP contract test in `crates/server/tests/caption_alt_text.rs`).
- Known risks: uncompiled/unrun under no-cargo operator order; TS codegen (`packages/web-ui/src/gen/`) owed at finalization.

## Read-verified 2026-12-18 (no gates run)

- HTTP seam present on branch `fix/verify-grid-replay-2026-12-18`: handler `crates/server/src/routes/image_caption.rs` (`StubCaptioner` at :85), OpenAPI registration (`crates/server/src/routes/openapi.rs:103, 360-361`), Salvo mount (`crates/server/src/salvo_routes/generation.rs:35`), metrics route label (`crates/server/src/metrics.rs:110`).
- Sidecar module present: `crates/server/src/caption_sidecar.rs`; integration test file `crates/server/tests/caption_alt_text.rs` present.
- Still absent on branch: any VLM-backed `Captioner` impl and any bundle-record/status DTO field carrying the caption (open remainder, requires DTO + gen regen).

Box status: ticket has no checkbox list; Status stays `in-progress` (VLM path + bundle-field projection unmet).

Owed gates (exact commands):

    cargo test --locked -p honkbox-server --test caption_alt_text
    cargo clippy --locked -p honkbox-server --all-targets -- -D warnings
    bun run codegen:check

## Verified (2026-12-19)

- [x] VLM-backed captioner reuses the existing vision seam: `VlmCaptioner` at `crates/server/src/routes/vlm_ocr.rs:286` -> `caption` (`:261`) -> shared `run_vision_chat` (`:134`) reusing `vision_model`, `chat_pipeline`, GPU lease `admission::acquire(ResourceKind::Llm)`, `admit_then_register`/`JobKind::Chat` and blocking `pipe.complete`. Existing `recognize` (`:202`) uses the same helper. Backend id `vlm-mtmd-captioner` (`:257`). Evidence: `vlm_captioner_uses_vision_chat_seam_and_writes_sidecar` (fake `LlmPipeline` injected via `AppConfig.llm`, offline).
- [x] Stub path retained for feature-off/no-vision-model: handler selects `VlmCaptioner` only when `vlm_ocr::available(config)` (`crates/server/src/routes/image_caption.rs:112`), else `StubCaptioner`. Evidence: `post_images_caption_http_writes_sidecar_and_rejects_bad_input`.
- [x] Caption lands in `caption.json`: async `write_caption_sidecar` (`crates/server/src/caption_sidecar.rs:156`) bounds description and persists via `spawn_blocking` atomic write; test reads sidecar and asserts description/backend. Evidence: `vlm_captioner_uses_vision_chat_seam_and_writes_sidecar`, `stub_captioner_writes_and_reads_additive_sidecar_atomically`, `long_description_is_bounded_and_marked_truncated`, `empty_image_and_empty_description_are_rejected`.
- [x] Additive optional record field projected: `GenerationRecord.description: Option<String>` (`crates/api-types/src/api/jobs.rs:110`, `#[serde(default, skip_serializing_if = "Option::is_none")]`), projected from bounded `caption.json` in `job_records::read_record` (`crates/server/src/routes/job_records.rs:73`). Evidence: `caption_description_is_projected_into_job_records` (single + list `/v1/jobs/records`), `legacy_record_without_caption_deserializes_and_serializes_unchanged` (deserializes + serializes byte-shape unchanged).
- [x] TS/OpenAPI regenerated by `cargo test -p honkbox-api-types`: `packages/web-ui/src/gen/api-types.ts` adds optional `description?: string | null`; `packages/web-ui/src/gen/openapi.json` adds optional `description` property. `bun run codegen:check` exits 1 only on this lane's uncommitted regenerated diff (expected; passes once committed).

Gate table (2026-12-19, `CARGO_TARGET_DIR=/tmp/honkbox/cargo` for cargo gates):

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 patches already applied |
| `cargo fmt --all -- --check` | 0 | clean |
| `cargo test --locked -p honkbox-server --test caption_alt_text` | 0 | 688 passed, 1 ignored |
| `cargo test --locked -p honkbox-server --bin honkbox jobs` | 0 | 112 passed, 661 filtered out |
| `cargo test --locked -p honkbox-api-types` | 0 | 61 passed |
| `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 0 | 0 errors (28 warnings from dependency build-script bindings) |
| `bun run codegen:check` | 1 | expected: only own uncommitted `packages/web-ui/src/gen/{api-types.ts,openapi.json}` diff (api-types 61 pass, OpenAPI 99 routes, ash ok) |
| `bun run plan:index:validate` | 0 | 34 epics / 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

## Owed gates (2026-12-19)

Not run in this lane (out of scope per assignment; wide/master finalization gates):
- [ ] `bun run test:server` — not run (wide server suite excluded by assignment)
- [ ] `bun run lint:rs` — not run (wide lint excluded by assignment)
- [ ] `bun run check` — not run (full workspace pipeline excluded by assignment)
- [ ] `cargo test --locked -p honkbox-server --test job_records` — not run (full server/wide tests excluded; `job_records` projection covered by `caption_description_is_projected_into_job_records`)

## Correction (2026-12-19)

- Retracting the `Status: done` flip: the ticket's own Verification commands (`:11`) were not all run/green — `bun run test:server` and `bun run lint:rs` were not run (they are named under Owed gates above), and `bun run codegen:check` exited 1 on this lane's uncommitted regenerated `packages/web-ui/src/gen/{api-types.ts,openapi.json}` diff. Status is back to `in-progress`.
- Scoped gates that DID pass on 2026-12-19 (with `CARGO_TARGET_DIR=/tmp/honkbox/cargo` for cargo):
  - `bun scripts/vendor-patches.ts sync` — exit 0
  - `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` — exit 0
  - `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test caption_alt_text` — exit 0 (688 passed, 1 ignored)
  - `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox jobs` — exit 0 (112 passed, 661 filtered out)
  - `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-api-types` — exit 0 (61 passed)
  - `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` — exit 0 (0 errors; 28 dependency build-script warnings)
  - `bun run plan:index:validate` — exit 0 (34 epics / 553 tickets)
  - `bun run docs:check` — exit 0 (31 files, links ok)
- Exact commands required to return to `done` (all must exit 0, with the regenerated `packages/web-ui/src/gen/*` committed so `git diff --exit-code` is clean):
  - `bun run test:server`
  - `bun run codegen:check`
  - `bun run lint:rs`
  - and the scoped gates listed above re-run green.
- Post-fix re-run (OCR error label restored to `vlm OCR task failed`): `vendor-patches.ts sync`, `cargo fmt --all -- --check`, `plan:index:validate`, `docs:check`, and `cargo test --locked -p honkbox-server --test caption_alt_text` all exit 0 (688 passed, 1 ignored). `cargo test --locked -p honkbox-server --bin honkbox jobs` exited 101 building `llama-cpp-sys-4` with `No space left on device`; `/tmp` was 85G used / 1.7M available, so `honkbox-api-types` and clippy re-runs were not attempted — environment failure in the shared `/tmp/honkbox/cargo` target dir, nothing cleaned.

## Verified (2026-12-20, lane wave15/l2-tickets)

Both owed scoped gates re-run green on base master `c240d29d` (`CARGO_TARGET_DIR=/tmp/honkbox/cargo`),
before the 2026-12-20 operator hold on further checks:

| Gate | Exit | Result |
|---|---:|---|
| `cargo test --locked -p honkbox-server --test caption_alt_text` | 0 | exit 0 (per-test counts not captured; prior 2026-12-19 run: 688 passed, 1 ignored) |
| `cargo test --locked -p honkbox-server --bin honkbox jobs` | 0 | 112 passed, 0 failed, 663 filtered out |

First `--bin honkbox jobs` attempt exited 101 with `E0063: missing fields animation_readiness,
lod_set, origin ... in initializer of EngineBundleManifest` at `crates/server/src/engine_bundle.rs:357`
even though both the struct (`crates/api-types/src/api/jobs_3d.rs:512-528`) and the literal carry the
same seven fields on this base — shared-target-dir contamination: a sibling lane had built
`honkbox-api-types` (with new `EngineBundleManifest` fields from its branch) into the shared
`/tmp/honkbox/cargo`, and the server build reused that stale rmeta. NOT a master compile break and
NOT the `DownloadRequest.profile` E0063 warned about for this base. Forcing an api-types rebuild
(`touch crates/api-types/src/{lib.rs,api/jobs_3d.rs}` + `cargo build --locked -p honkbox-api-types`,
exit 0) cleared it; the retry was green. One environmental retry, no `cargo clean`, nothing killed.

Still owed (gate not run — operator hold 2026-12-20): `bun run test:server`, `bun run codegen:check`,
`bun run lint:rs`. Status stays `in-progress`.