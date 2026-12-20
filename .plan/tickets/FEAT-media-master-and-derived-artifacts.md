# FEAT: Lossless media masters and derived final artifacts

Status: in progress
Priority: P1
Epic: epic-output-formats
Owner: surfaces-lane
Acceptance: durable image and speech job bundles preserve the exact worker master, name every derived final in a deterministic `manifest.json`, record source hashes and actual transforms/tool/color/audio metadata, and never apply enhancement or normalization implicitly.
Verification: `cargo test --locked -p honkbox-sd-core`, `cargo test --locked -p honkbox-server --test images --test edits --test image_ops --test audio --test job_content`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/media-masters-audio-video-2026-11-25.md`, `FEAT-image-output-formats.md`, `FEAT-audio-output-formats.md`, `FEAT-job-bundle-zip.md`, `TASK-job-result-artifact-selection-metadata.md`, `FEAT-comfy-video-audio-templates.md`, `epic-audio-streaming.md`
Resources: stub image/TTS backends; per-test temp data dirs and synthetic PCM/RGBA fixtures; CPU blocking pool only; no shared artifact root, model weights, GPU lease or audio device

## Context

[FACT] `sd-core::GeneratedImage` is RGBA8 and `SynthesizedAudio` is mono PCM16.
PNG/JPEG/lossless-WebP and WAV/PCM/FLAC/Opus encoders already exist. Generation
and speech currently retain only the requested final; image ops retain only its
encoded output.

[FACT] `jobs::write_atomic`, job GC, `artifacts::Registry::put_bytes`, the flat
bundle ZIP route and format registry already provide transport and bounds.
Generation/ops bundles do not currently write `manifest.json`, although the
single-file bundle route requires it. `write_ops_bundle` writes `ops.json` before
its outputs despite its artifact-first contract.

[FACT] Content-addressed blobs are role-neutral. The same bytes may be master
and final in one job, or a final in one job and a source in another. Role and
lineage therefore belong in a per-job manifest, not `ArtifactInfo` or a global
format flag.

[INFERENCE] “Lossless master” means lossless relative to the worker's RGBA8 or
PCM16 result. It does not recover model latents, float buffers, scene-linear HDR
or pre-quantization audio. The manifest must say so truthfully.

## Scope

One additive per-job `manifest.json` contract, used by:

- `/v1/images/generations` and `/v1/images/edits`, inline and artifact delivery;
- `/v1/image-ops` when a data dir is configured;
- `/v1/audio/speech` and `/v1/synthesize` when a data dir is configured.

No native video generation, ComfyUI graph, demux/mux, new model family, codec,
Python/PyTorch runtime, FFmpeg process or normalization dependency is added.
Comfy and future native video outputs consume the same manifest later.

## Change

### Shared manifest

Add `honkbox.media-manifest/1` serialization in the existing jobs/bundle layer.
Write it with `write_atomic` **after every referenced file**; never update a
published manifest in place. Use stable ordering and omit volatile fields.

Required fields:

- `artifacts[]`: bundle filename, role (`master` or `derived_final`), media kind,
  format/container, bytes, SHA-256, optional artifact id, `derived_from`, and
  explicit `lossless: bool`.
- `sources[]`: logical source/input kind and exact SHA-256 when bytes exist;
  verified model digest when known; explicit null otherwise.
- `transforms[]`: only operations actually applied, in semantic order, with
  closed parameters and tool name/version.
- `tool`: honkbox version, backend/engine identity and encoder identity already
  available at the route.
- `color`: pixel encoding/alpha handling; transfer function and ICC digest only
  when known. Current RGBA8 is not labeled scene-linear or HDR.
- `audio`: encoding, channels/layout, sample rate, sample count and duration for
  audio artifacts; null for non-audio jobs.
- `measurements[]`: empty unless measured; method/tool version, scope, units and
  value required for any sample peak, true peak or loudness entry.
- `processing`: empty by default. No implicit enhancement, cleanup, gain change,
  limiting, normalization or color conversion.

The manifest is also the existing `job_content` allowlist: every artifact name
must be a safe top-level filename, and `manifest.json` is written last. Reuse the
existing 256-entry/512 MiB ZIP limits, artifact byte cap and job GC; over-cap
output is rejected, never truncated or silently reduced to only the final.

### Image generation and edits

- Extend the existing encode seam to produce the requested final and a PNG master
  from one borrowed RGBA8 buffer. Do not decode the final again or clone the
  full pixel buffer solely to create the master.
- PNG final: one file referenced as both `master` and `derived_final`.
- Lossless WebP final: one file may carry both roles; record the container
  transform truthfully.
- JPEG final: `master_00.png` plus `final_00.jpg`; the final records JPEG quality
  and `derived_from` the master digest.
- Keep existing response bytes, filenames, MIME types, NSFW annotations and
  `final_00.json` fields unchanged. `request.json` continues to carry generation
  provenance; the manifest adds source/output hashes and roles.
- Artifact delivery collects final/master artifact ids before publishing the
  manifest. Emit the existing `job_result` metadata only after the manifest is
  durable; the requested final remains primary. Do not add a second role field
  to the flat event DTO in this ticket.
- Inline bundle writes remain best-effort; artifact delivery remains strict. A
  failed strict bundle/manifest write returns the existing named error and
  exposes no completed bundle.

### Image ops

- Preserve the processed RGBA8 PNG master before delivery encoding, applying the
  same one-file/two-file rules as generation.
- Keep the existing input/output hashes, command hash, tool version and EXR
  `map`/`preview` behavior. An EXR tonemap preview is not an HDR master.
- Fix `write_ops_bundle` ordering: command, all output/master files, `ops.json`,
  run log, then `manifest.json`. A crash may leave orphan artifacts but never a
  manifest claiming missing bytes.
- Keep the current inline `outputs[]` response shape and optional bundle warning.

### Speech and synthesis

- Add a best-effort durable bundle when `data_dir` is configured. Use the job's
  existing ULID as the bundle directory and return an optional `X-Bundle-Id`
  response header on success; preserve `X-Job-Id` and all response bytes/MIME.
- Canonical `master_00.wav` wraps the exact mono PCM16 worker result. WAV final
  shares those bytes; PCM, FLAC and Opus finals are derived. FLAC is lossless
  relative to PCM16; Opus is explicitly lossy.
- Stream the WAV master from PCM16 to its `.part` file and hash while writing;
  do not create a whole extra WAV `Vec` solely for persistence. Reuse the existing
  WAV layout and encoders for final bytes.
- Record exact input-text SHA-256, model/voice selection, requested and actual
  sample rate, backend id, channel layout and sample count. Record a rate transform
  only when the worker actually changed the rate; never infer one from a request
  alone. Unknown model digests stay null.
- Bundle failure logs a warning and omits `X-Bundle-Id`; it does not discard an
  otherwise successful synthesis. No data dir means no bundle and no header, as
  today.
- Document the additive header in the route/OpenAPI description. No binary
  response DTO or API-version change is needed.

### Explicit processing boundary

- Existing typed image-op commands remain the only enhancement operations in
  this ticket; they are explicitly requested and recorded.
- This ticket adds no audio normalization or cleanup switch. A later ticket must
  depend on this manifest and provide an explicit mode/target, measured
  before/after values and bounded CPU work.
- Reject unsupported processing parameters. Never ignore them, auto-normalize,
  auto-denoise, auto-limit, auto-colour-correct or silently resample beyond the
  worker's existing requested-rate behavior.

## Acceptance detail

1. A JPEG generation bundle contains a valid RGBA8 PNG master, the unchanged
   JPEG final, and a manifest whose hashes match the files and whose final points
   to the master. PNG and lossless WebP do not duplicate identical bytes.
2. Generation and edit inline/artifact tests preserve existing response bytes,
   MIME, bundle naming, annotations and primary artifact selection. Artifact ids
   in the manifest resolve to the same content-addressed bytes.
3. Image-op bundles write every declared output before `ops.json` and the
   manifest. Existing resize/crop/rotate/grayscale/format/matting and EXR
   map/preview tests still pass without changed response shapes.
4. Speech WAV/PCM/FLAC/Opus and native synthesize tests retain exact response
   bytes/MIME. Configured bundles contain the PCM16 WAV master, requested final,
   correct mono layout/rate/sample count and optional `X-Bundle-Id`; no data dir
   or failed best-effort write leaves no false bundle header.
5. Manifests contain no ULID, timestamp, elapsed time, host path, ComfyUI path,
   token or raw data-URI payload. Rebuilding identical logical content yields
   identical manifest bytes; ZIP determinism remains intact.
6. Unknown model/source hashes, transfer functions and measurements are explicit
   null/empty values, never invented. No manifest says `normalized`, `denoised`
   or `lossless` without the operation/representation that makes it true.
7. A master/final over the existing artifact or bundle cap fails honestly. No
   output is truncated, silently dropped or replaced by a lower-resolution
   version. Memory tests show no decode-of-final or full RGBA/PCM clone added
   solely for master creation.
8. `GET /v1/jobs/{id}/bundle.zip` includes the manifest deterministically;
   `GET /v1/jobs/{id}/content/{name}` serves manifest-listed master/final files
   and still rejects traversal, symlinks, unlisted names and oversized files.
9. Feature/default builds add no dependency or lockfile entry. Existing WAV,
   FLAC, Opus, PNG, JPEG and WebP paths remain the only default codecs.

## Non-goals

- Native video generation/muxing, audio extraction from video, realtime STT,
  diarization, voice cloning or cloud fallback.
- New codec/runtime dependencies, FFmpeg/OIIO/PyTorch integration, EXR write or
  frame sequences.
- New global artifact roles, a second sidecar convention, raw workflow JSON,
  automatic enhancement/normalization or historical backfill of old bundles.
- Changing response payloads or making best-effort inline persistence fail an
  otherwise successful request.

## Verification

Commands to run after implementation (not run for this ticket):

```sh
cargo test --locked -p honkbox-sd-core
cargo test --locked -p honkbox-server --test images --test edits
cargo test --locked -p honkbox-server --test image_ops --test audio
cargo test --locked -p honkbox-server --test job_content
bun run codegen:check
bun run check
```

git issue: cca71b5

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added `encode_image_ref` and `encode_image_with_master` (`EncodedImagePair`) in `crates/sd-core/src/lib.rs` to encode the requested final and (for lossy JPEG) a lossless PNG master directly from one borrowed RGBA8 buffer without cloning pixels or decoding the final.
- Added `crates/server/src/media_manifest.rs` implementing deterministic `honkbox.media-manifest/1` serialization (no ULID, timestamp, elapsed time, host path, or raw data-URI payload), filename/cap validation, streaming `write_wav_master_streaming`, and `write_speech_bundle`.
- Wired image generations, image edits, image ops, `/v1/audio/speech`, `/v1/synthesize`, and `job_content` MIME mapping: masters/outputs are written before sidecars and `manifest.json` LAST; artifact delivery promotes final + master ids and publishes the manifest BEFORE emitting `job_result`; speech routes return additive `X-Bundle-Id` only when durable persistence succeeds.
- Finalization commands owed: `cargo test --locked -p honkbox-sd-core`, `cargo test --locked -p honkbox-server --bin honkbox jobs`, `cargo test --locked -p honkbox-server --test images --test edits --test image_ops --test audio --test job_content`, `bun run codegen:check`, `bun run check`.
- Known risks: all code and tests are formatted with `rustfmt --edition 2024` only and are UNRUN; batch generation `write_batch_bundle` still keeps per-variant sidecars (full batch manifest integration is covered with `TASK-grid-sweep-axes`); `images_generate.rs` and `jobs.rs` gained new helpers that should be checked against clippy pedantic and file-size budgets at finalization.


## Verified (2026-12-19)

- Batch/grid generation now publishes one deterministic `manifest.json` listing every variant and the contact sheet, and retains `master_XX.png` for JPEG variants with `derived_from` links and artifact ids (implemented in `crates/server/src/jobs.rs` and `crates/server/src/routes/images_generate.rs`).
- New integration coverage: `jpeg_batch_bundle_writes_masters_manifest_links_and_resolvable_artifacts` in `crates/server/tests/batch_generation.rs`; grid manifest assertions added to `grid_sweep_renders_labeled_sheet_with_canonical_cell_hashes_and_presets`; single JPEG/WebP manifest assertions added to `bundle_sidecar_agrees_with_output_format` in `crates/server/tests/images.rs`.
- `cargo fmt --all -- --check`: exit 0. `bun run plan:index:validate`: exit 0 (34 epics, 553 tickets). `bun run docs:check`: exit 0 (31 files).
- Ordering/atomicity corrected: `write_batch_bundle_with_media` attaches the policy trail (`policy-decisions.jsonl` + `policy-decisions.pointer.json`) before any variant file and before the final atomic `manifest.json` write (`crates/server/src/jobs.rs:1025,1075`); `write_batch_bundle_strict` now hands the log to that writer instead of calling `attach_to_bundle` after the manifest (`crates/server/src/routes/images_generate.rs:449-466`). The new assertion in `jpeg_batch_bundle_writes_masters_manifest_links_and_resolvable_artifacts` checks the policy files exist and that no other bundle file is newer than `manifest.json` (code-read only; test unrun, see Owed gates).
- Manifest truthfulness corrected: JPEG color alpha records `dropped` (the encoder drops alpha and copies RGB, `crates/sd-core/src/profile_encode.rs:45-49`) instead of `opaque_flattened` in generation, batch and ops manifests (`crates/server/src/jobs.rs:805,1365,1634`); the batch manifest records the `embed_metadata` transform (`honkbox.generation/1`, scope `final` per format and `contact_sheet`) for artifacts that actually carry the embedded generation record (`crates/server/src/jobs.rs:1249-1251,1324-1326`); the multi-variant contact sheet's `derived_from` is an explicit `unknown` marker instead of `null`, and every sheet input is listed in `sources[]` with name, SHA-256 and artifact id (`crates/server/src/jobs.rs:1253-1297`).
- Re-ran after the corrections: `cargo fmt --all -- --check` exit 0; `bun run plan:index:validate` exit 0 (34 epics, 553 tickets); `bun run docs:check` exit 0 (31 files).


## Owed gates (2026-12-19)

- `cargo test --locked -p honkbox-server --test images` and `--test batch_generation`: blocked before linking by pre-existing sibling errors: `routes/downloads.rs` missing `downloads::bootstrap::ERROR_CODE_MIXED_REQUEST`, and `DownloadRequest` initializers missing `profile` in `downloads/bootstrap.rs`, `downloads/manager.rs`, `downloads/adapters/tests.rs`, `downloads/options/tests.rs`, `routes/model_catalog_search.rs`. No test counts exist.
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`: not run / owed due same compile blocker.
- `git diff --name-only master...fix/bughunt-wave13-2026-12-19` and `git log --oneline -5`: not run because harness rule `no-git-state-investigation` interrupted git-state commands; hazard overlap unverified.
- ZIP determinism is NOT claimed (known limitation): the flat bundle ZIP includes every top-level regular file (`crates/server/src/routes/job_content.rs:404-437`), among them `policy-decisions.jsonl` and `policy-decisions.pointer.json`; each policy record carries the job ULID (`job_id`, `crates/server/src/jobs/policy_decisions.rs:33`) and wall time (`wall_time_ms`, `:61`), so two identical requests produce different ZIP bytes. Acceptance item 5's "ZIP determinism remains intact" is therefore unproven; only `manifest.json` bytes are deterministic.
- The new batch/grid ordering and truthfulness assertions have not executed: `--test batch_generation` and `--test images` still stop at the pre-existing sibling compile errors above, so the mtime-order check and the manifest-field checks are code-read only.

## Landing gates (2026-12-20)

Committed on `lane/wave15-2026-12-19` as `430828f3` (follow-up `f0158c52`), rebased onto master `c240d29d`, whose server crate compiles.

- `cargo test --locked -p honkbox-server --test batch_generation`: EXIT 0, 685 passed / 1 ignored. The new mtime-order and manifest-field assertions now execute.
- `cargo test --locked -p honkbox-server --test images`: EXIT 0, 724 passed / 1 ignored.
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`: EXIT 0 (only warnings from generated third-party bindings).
- `cargo fmt --all -- --check`: EXIT 0. `bun run plan:index:validate`: EXIT 0. `bun run docs:check`: EXIT 0.

Still Owed: `cargo test -p honkbox-sd-core`, `--test edits`, `--test image_ops`, `--test audio`, `--test job_content`, `bun run codegen:check`, `bun run check`. ZIP determinism remains unclaimed: the policy trail files carry the job ULID and wall time. Status stays `in-progress`.

## Media slice gates (2026-12-20)

Worktree `tree/lane-wave15-2026-12-19`, branch `lane/wave15-2026-12-19`, tip `1fdd988b` (rebased on master `c240d29d`). `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, `--locked`.

- `cargo test --locked -p honkbox-sd-core`: EXIT 0, 74 passed / 2 ignored (4 suites).
- `cargo test --locked -p honkbox-server --test edits --test image_ops --test audio --test job_content`: EXIT 0, 2820 passed / 4 ignored. Per target (each also EXIT 0): `edits` 718 passed / 1 ignored; `image_ops` 710 passed / 1 ignored; `audio` 700 passed / 1 ignored; `job_content` 692 passed / 1 ignored. Combined and per-target runs agree exactly.
- `bun run codegen:check`: EXIT 1. The `honkbox-api-types` Rust tests pass (61 passed) and the OpenAPI/ash-shader checks pass ("openapi covers all 100 mounted routes", "ash shaders align: 29 sources, 29 includes"), but the final `git diff --exit-code -- packages/web-ui/src/gen/` fails on `packages/web-ui/src/gen/openapi.json`: the regenerated document gains the `DownloadRequest.profile` property (description "Named curated bootstrap profile ..."). That field is the sibling downloads/bootstrap change in `crates/api-types`, not this slice; `packages/web-ui/src/gen/api-types.ts` itself is unchanged after regeneration and dprint. Nothing was committed or restored.

### ZIP determinism finding (code-read)

The bundle ZIP writer is byte-deterministic for identical bundle file contents: `build_zip` in `crates/server/src/routes/job_content.rs:400-461` sorts entries by name (`:438`), and `zip_options` (`:327-334`) pins deflate level 6, `zip::DateTime::default()` (no wall clock), `0o644`, and no ZIP64. The existing test `zip_bytes_are_deterministic_across_runs` (`crates/server/tests/job_content.rs:181`) proves identical file contents, creation order and mtimes produce identical ZIP bytes. The whole-archive bytes are NOT reproducible across identical logical requests because the flat snapshot includes `policy-decisions.jsonl` and `policy-decisions.pointer.json`, whose records embed the job ULID (`job_id`, `crates/server/src/jobs/policy_decisions.rs:33`) and wall time (`wall_time_ms`, `:61`). `manifest.json` bytes remain deterministic (canonical serialization, `BTreeMap` params). Making the archive deterministic would require normalizing or dropping that audit trail, which would falsify the audit record; `policy_decisions.rs` and the ZIP route are outside this slice's owned files, so the finding is recorded rather than changed.

Remaining Owed: `bun run check` (not run in this slice), and `bun run codegen:check` is red only on the sibling `DownloadRequest.profile` OpenAPI drift above. Status stays `in-progress`.
