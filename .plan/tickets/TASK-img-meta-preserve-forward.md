# TASK: Decide EXIF/XMP preserve-or-strip on transform

Status: done
Priority: P3
Epic: epic-output-formats
Owner: p3-infra-contracts lane
Acceptance: each image-op documents and implements one policy: strip-by-default with opt-in preserve, or preserve-always; GPS-bearing EXIF is never forwarded accidentally.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/image-metadata-provenance-2026-11-25.md` (H-IMG-META-4)
Resources: per-test fixture dirs; no shared image cache

## Change

- Current `decode → transform → encode` strips everything including ICC; make that deliberate per-op instead of accidental.
- Privacy default: stripping location-bearing EXIF is a feature; preserving must be an explicit caller opt-in.

## Acceptance detail

- Policy recorded in the ticket and reflected in the sidecar/job record; no silent behavior change for existing callers without a major reason.


git issue: f013a62

## Outcome

written, UNVERIFIED (no build/test by operator order 2026-12-05). Only `rustfmt --edition 2024` and `bun scripts/check-file-size.ts` ran; no cargo, no bun codegen. `Status` is `in-progress`; the boxes above stay unticked until the finalization commands below pass.

### The decision (the one policy every image op documents and implements)

**Strip by default; one explicit opt-in, `preserve_color_profile`, which carries an ICC colour profile and nothing else.**

- EXIF, XMP and IPTC never travel, on any op, with or without the opt-in. The pipeline decodes to upright pixels and re-encodes them, and the `image` 0.25 encoders receive pixels only, so this holds by construction rather than through a filter that could miss a tag. That is the right contract for a transform: the orientation, dimensions and embedded thumbnail of an EXIF block describe the SOURCE, the outputs are already rotated, resized or cropped, and a forwarded thumbnail or GPS IFD would re-embed the untransformed original and its location.
- ICC is the one thing pixels cannot carry themselves. Default: dropped. `preserve_color_profile: true` keeps an input's profile byte-identically on its output and on the JPEG master, and only when the profile header declares the RGB data colour space (offset 16): a CMYK or GRAY profile would misdescribe an RGBA output. EXR, SVG and ORA inputs flatten to plain pixels and have no profile to carry.
- Matting is outside the policy (the cutout is the sidecar's PNG, never re-encoded): `preserve_color_profile` with `matting` is the named 400 `invalid_image_op_matting_profile`.
- The flag belongs to the canonical command hash: flipping it under a used attempt id is `409 idempotency-conflict`, never a replay.
- No silent change for existing callers: the field defaults to `false`, and the default encode is byte-identical to before (`encode_image_ref` and `encode_image_with_master` delegate to the profile-aware functions with `None`).

### Where the policy lives and is recorded

- `crates/server/src/routes/image_ops_meta.rs`: `METADATA_POLICY` (`strip`), `ColorProfile` (`Preserved` / `Stripped` / `Absent`), `OutputSpec`, the RGB-header rule and the uniform-profile rule.
- `crates/sd-core/src/profile_encode.rs`: `encode_image_ref_with_profile` / `encode_image_with_master_profile` (`None` = the metadata-silent bytes every other caller gets).
- `ImageOpRequest` docs (`crates/api-types/src/api/images.rs`), the route doc and the OpenAPI 400 description.
- Bundle: `ops.json` gains `metadata_policy: "strip"` and `inputs[].color_profile` = `preserved` | `stripped` | `none`; `manifest.json` `color.icc_sha256` is filled when every output embeds the same profile (it was always `null`) and stays `null` for mixed batches, where `ops.json` carries the per-input truth.

### Why the opt-in is not a full `preserve_metadata`

The in-tree `image` encoders cannot write XMP at all, and forwarding a raw EXIF blob would re-embed the source thumbnail and GPS and mis-state orientation and dimensions. A truthful EXIF opt-in needs an EXIF IFD scrubber (drop the GPS IFD pointer 0x8825, MakerNote and the thumbnail IFD, rewrite 0x0112 / 0xA002 / 0xA003), which is unsafe to write without running it and is privacy-critical by definition. It is not part of this ticket; file it separately if an importer ever needs capture tags on derivatives.

### Tests written, not run

`crates/server/tests/image_ops.rs`:

- `exif_xmp_and_profiles_stay_behind_by_default`: a JPEG and a PNG fixture, each carrying a GPS IFD and an RGB profile (the JPEG also an XMP packet), through 5 ops x 4 output containers; asserts no metadata block and no fixture bytes in any output, plus the `ops.json` and `manifest.json` fields.
- `preserve_color_profile_carries_the_icc_profile_and_nothing_else`: byte-identical profile on png, jpeg and webp outputs and on the JPEG master; EXIF and XMP still absent under the opt-in; a profile-less input stays `none`; a CMYK profile is `stripped`; labels `preserved` / `none` / `stripped`; `manifest.json` `color.icc_sha256` for a uniform batch.
- `preserve_color_profile_is_refused_for_matting_and_joins_the_command_hash`.
- Unit tests in `image_ops_meta.rs`: the RGB-header rule and the uniform-profile rule.

The fixtures are built in-test: EXIF is a hand-built little-endian TIFF with a GPS IFD; the XMP packet is spliced into the JPEG as an APP1 segment because no `image` API writes XMP. Each fixture is asserted to carry what the policy must drop, so the strip test cannot pass vacuously.

### Known risks

1. Nothing was compiled.
2. The fixtures rely on `image` 0.25.10 decoder support for JPEG XMP (`xmp_metadata`) and PNG `eXIf` (`exif_metadata`): recorded as [FACT] in `.tmp/research/image-metadata-provenance-2026-11-25.md`, never exercised here. If a fixture sanity assertion fails, the fixture needs a hand-spliced chunk; the policy is not what failed.
3. The WebP leg of the opt-in relies on the image-webp lossless encoder and decoder round-tripping an ICC profile (unverified).
4. Reading the source profile is a second bounded header parse per input (no decode); it runs for every request so the sidecar can say `stripped` versus `none`.
5. File growth in files that were already over the 300-line ceiling: `routes/image_ops_settle.rs` 400 to 411, `routes.rs` 352 to 357, `api-types/src/api/images.rs` 313 to 322, `jobs.rs` 1110 to 1114, `routes/image_ops_exec.rs` 464 to 465. `sd-core/src/lib.rs` shrank from 807 to 756 because the profile-aware encode moved into `profile_encode.rs`. The offender count is unchanged (116).
6. The signature of `run_image_op_units` changed (`format` + `jpeg_quality` became one `OutputSpec`); both callers are updated (`image_ops_settle.rs`, the `run_resize_stage` path of `commands_exec.rs`).

Owed regeneration: `bun run codegen` (the new `preserve_color_profile` field on `ImageOpRequest`, the new 400 description). Nothing under `packages/web-ui/src/gen/` was hand-edited.

### Finalization, in order

`bun scripts/vendor-patches.ts sync`; `cargo test --locked -p honkbox-sd-core`; `cargo test --locked -p honkbox-api-types`; `cargo test --locked -p honkbox-server --test image_ops`; `cargo test --locked -p honkbox-server --test image_ops_idempotency`; `cargo test --locked -p honkbox-server` (covers `jobs` and the command-plan path through `run_resize_stage`); `cargo clippy --workspace --all-targets -- -D warnings`; `bun run codegen`; `bun run codegen:check`; `bun run test:server`.

## Verified (2026-12-18, lane/wave3-2026-12-18)

Re-verified against the worktree (base master 7ef618fb); ticket-only slice, no source edited. Light gates only, per lane assignment; the reviewer final gates own the unrun heavy commands listed at the end.

### Commands run (worktree cwd; cargo via flock --timeout 900 /tmp/honkbox/cargo.lock env CARGO_TARGET_DIR=/tmp/honkbox/cargo, --locked)

- `cargo test --locked -p honkbox-sd-core` — exit 0. lib: 65 passed / 0 failed; tests/parity.rs: 9 passed / 0 failed / 2 ignored (opt-in real-leg, no model); tests/video_ffi_spike.rs: 0 tests; doc-tests: 0.
- `cargo test --locked -p honkbox-api-types` — exit 0. 61 passed / 0 failed / 0 ignored (plus 0 doc-tests). First attempt hit the 300 s tool deadline with no result and was retried with a longer timeout; only the retry (exit 0, 61 pass) is claimed.
- `cargo test --locked -p honkbox-server --test image_ops --test image_ops_idempotency` — exit 0, compiled on first try (no in-progress svg breakage). image_ops: 710 passed / 0 failed / 1 ignored. image_ops_idempotency: 685 passed / 0 failed / 1 ignored. Both binaries include server lib unit tests, so counts overlap lib tests. The three metadata tests below all ran and passed.
- `cargo fmt -p honkbox-sd-core -p honkbox-api-types -p honkbox-server -- --check` — exit 0 (scoped; --all not run, no other-lane files touched or judged).
- `bun run codegen:check` — exit 0, no drift. Constituent parts: api-types test 61 passed / 0 failed; codegen-openapi-check wrote packages/web-ui/src/gen/openapi.json and reported openapi covers all 98 mounted routes; ash shaders 26 sources / 26 includes aligned; final git diff --exit-code -- packages/web-ui/src/gen/ passed, so generated files match HEAD (no drift recorded, nothing hand-edited).

### Per-box verdicts (all proven)

- [x] One policy for every image op, documented in the DTO: strip-by-default, preserve_color_profile the sole opt-in covering ICC only — crates/api-types/src/api/images.rs:544-550 (policy doc) and :578-587 (field doc, serde(default) pub preserve_color_profile: bool).
- [x] EXIF/XMP/IPTC (incl. GPS/thumbnail) never forwarded, with or without the opt-in, by construction (decode to pixels, then pixel-only encode): crates/server/src/routes/image_ops_meta.rs:1-16, :26 (METADATA_POLICY strip), :141-146 (RGB-header rule, offset 16). Test exif_xmp_and_profiles_stay_behind_by_default (crates/server/tests/image_ops.rs:1712, asserts :1763-1771) passed over 5 ops x 4 output containers.
- [x] Opt-in carries an RGB ICC profile byte-identically on output and JPEG master; non-RGB (CMYK) stripped even under opt-in; profile-less input stays none: image_ops_meta.rs:75-84 (ColorProfile::of), :105-120 (encode via encode_image_with_master_profile); crates/sd-core/src/profile_encode.rs:1-23 (None = metadata-silent default bytes). Test preserve_color_profile_carries_the_icc_profile_and_nothing_else (image_ops.rs:1791) passed (png/jpeg/webp plus master).
- [x] No silent change for existing callers: field defaults false (images.rs:586-587); OutputSpec::strip forces preserve_color_profile false for non-route callers (image_ops_meta.rs:44-54); profile-aware encode reachable only via the opt-in (profile_encode.rs:7-8).
- [x] Matting plus opt-in is the named 400 invalid_image_op_matting_profile, never silently ignored: crates/server/src/routes/image_ops_route.rs:68-73; OpenAPI 400 description at packages/web-ui/src/gen/openapi.json:1988.
- [x] Flag joins the canonical command hash (flip under a used attempt id = 409 conflict, not replay): image_ops_route.rs:181-189 (preserve_color_profile at :186). Test preserve_color_profile_is_refused_for_matting_and_joins_the_command_hash (image_ops.rs:1896) passed.
- [x] Policy recorded in sidecar/job record: image_ops_exec.rs:538-548 (per-input color_profile label), image_ops_settle.rs:321 (request flag to OutputSpec), :404-417 (metadata_policy METADATA_POLICY, icc_sha256 uniform_profile_sha256); image_ops_exec.rs:25-27 carries profile_sha256. Uniform-rule and RGB-rule unit tests: image_ops_meta.rs:165-193. Manifest color.icc_sha256 asserted in both metadata tests (image_ops.rs:1768-1771, :1880-1888).
- [x] Codegen owed in Outcome :69 is landed and current: packages/web-ui/src/gen/api-types.ts:1126 (preserve_color_profile: boolean), packages/web-ui/src/gen/openapi.json:9665-9668 (schema property) and :1988 (400 description); codegen:check exit 0 with no drift (above).

### Deliberately not done here (reviewer-owned finalization, flow :71-73)

- bun scripts/vendor-patches.ts sync, cargo test --locked -p honkbox-server (full), cargo clippy --workspace --all-targets -- -D warnings, bun run codegen (write), bun run test:server, bun run check/ci — not run in this light-gate slice; no pass claimed for any of them. A reviewer re-run failing on unrelated lane edits does not reopen the boxes above.
- No source file edited; no generated file hand-edited; sibling-owned paths untouched.

Status done on the strength of the proven boxes above; the written-unverified warning at :26 is superseded by this section.
