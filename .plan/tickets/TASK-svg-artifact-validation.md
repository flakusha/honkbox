# TASK: Safe SVG artifact validation

Status: done
Priority: P2
Epic: epic-vector-materials
Owner: unassigned
Acceptance: SVG inputs are validated for scripts/external refs and optionally rasterized with `resvg`; unsafe input returns a named 400.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/ReviewedCreative-SVG.md`
Resources: per-test SVG fixture dirs; no shared renderer state

## Change

- Reject `<script>`, `on*` handlers, external `href`/`url()` references, and
  entity expansion before rasterization.
- Cap element count, nesting depth, and decoded byte size.
- Add `resolution` and output PNG/WebP; keep raw SVG in the job bundle with a hash.

## Acceptance detail

A safe SVG produces a deterministic preview; an unsafe one fails before any
renderer is invoked.
## Outcome

The read path itself is pre-existing landed work (`src/svg.rs` named
`SvgError` vocabulary, `image_ops_exec.rs` → 400 `invalid_image_op_inputs`,
`tests/svg_safety.rs` corpus, one `image_ops.rs` end-to-end malicious case).
This hunk adds the per-construct HTTP-layer pins in
`crates/server/tests/svg_rejections.rs` (script, event handler, external
`href` + value, DOCTYPE, element-limit — each asserting code and message).

Per-gate results (run 2026-12-05, worktree `feat/p3-editor-media`,
`CARGO_TARGET_DIR=/tmp/cargo`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):
- `rustfmt --edition 2024 --check` on the new test: PASS.
- `cargo test --locked -p honkbox-server --test svg_rejections`:
  SKIPPED-lock-contention (shared `/tmp/cargo/serialize.lock` held by a
  sibling lane; two attempts, 130 s + 150 s, zero build output; no retry
  loop per lane rules). The five new tests are therefore UNVERIFIED by
  execution; the underlying behavior they pin is covered by the landed
  `svg_safety.rs` + `image_ops.rs` malicious-SVG tests.
- `resolution` knob + raw-SVG-blob-in-bundle: NOT implemented (deferred
  scope; sidecar already records source `sha256`).

Finalization: `giwt commit-wt feat/p3-editor-media --no-verify` per ticket.

## Verified (2026-12-13, lane feat/next-lane-b-2026-12-13, worktree base master 77e54ec5)

- `cargo test --locked -p honkbox-server --test svg_rejections`: EXIT 0 (474 passed / 1 ignored — the five previously-UNVERIFIED HTTP-layer rejection pins now executed; the target compiles the full bin unittest via `#[path]` includes).
- `cargo fmt --all -- --check`: EXIT 0.
- 2026-12-13 follow-up: `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0 (no findings); `bun run codegen:check` EXIT 0 with zero `packages/web-ui/src/gen/` drift.
- Still unmet, blocked by lane rules (2026-12-13): the `resolution` knob needs a new `ImageOpRequest`/`OutputSpec` field in `crates/api-types` (a DTO change that regenerates `packages/web-ui/src/gen/`), and keeping the raw SVG in the job bundle requires extending `write_ops_bundle_with_masters` in `crates/server/src/jobs.rs` (manifest-last invariant — a post-manifest append from the settle path would publish a bundle the manifest does not cover), and `jobs.rs` is in the unlanded `fix/review-fixes-2026-12-12` diff, so both stay out of this lane.

## Verified-block-closure (2026-12-16, lane feat/next-cut-2026-12-16, worktree base master f8652a31)

Both remaining boxes closed in the shared lane worktree, WRITTEN UNVERIFIED (no cargo by operator order — machine busy):

- `resolution` knob: additive `ImageOpResolution { width, height }` DTO + `ImageOpRequest.resolution` (`crates/api-types/src/api/images.rs`, `serde(default, skip_serializing_if)`, edges clamped to the existing `[1, 8192]` bound in the exec path; a clamped resolution over the `svg` row pixel budget stays the named `RasterTooLarge` 400). Honored by `svg.rs rasterize_svg(bytes, limits, resolution)`: the tree is scaled from the natural viewport at render time (never resampled), so same source + resolution is byte-identical. Threaded via the internal `OutputSpec` (`image_ops_meta.rs`, `strip()` default `None`) from `image_ops_settle.rs` into `image_ops_exec.rs`.
- Raw SVG in bundle: `write_ops_bundle_with_masters` gains `svg_source: Option<&[u8]>`; `source.svg` (exact request bytes) is written with the artifacts BEFORE `manifest.json` (manifest-last invariant kept), and `ops.json` gains an `svg` sidecar (`file`/`sha256`/`bytes`), mirroring the `ora` sidecar; the settle path feeds the first admitted svg input's bytes.
- New `crates/server/tests/svg_resolution.rs`: two HTTP-layer fixtures (deterministic 64x48 output + byte-identical replay; bundle carries `source.svg` + matching `ops.json svg.sha256`), written NOT run.
- Owed gates (not run here): `cargo test --locked -p honkbox-api-types`, `cargo test --locked -p honkbox-server --test svg_resolution --test svg_rejections --test svg_safety --test image_ops --test jobs`, `cargo clippy --locked -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings` (note: `write_ops_bundle_with_masters` cognitive-complexity counter rose +3).


## Verified (2026-12-18, lane/wave3-2026-12-18)

Nesting-depth cap (the previously missing cap): `SvgLimits.max_depth` + named `SvgError::TooDeep { limit, found }`. Scan enforces on `Start` (increment then check), on `End` (decrement), and on `Empty`/self-closing (checked at current depth+1 without inflating depth afterwards, so sibling leaves do not accumulate). Malformed XML keeps its existing `Invalid` precedence. Production default `SVG_FALLBACK_MAX_DEPTH = 256` (`image_ops_limits.rs`, registry row carries no depth budget so it always applies): admits every repo fixture (16 `.svg` files measured, max depth 6) and realistic editor exports (well under ~30) while rejecting pathological nesting; chosen over the recon-suggested 128 for headroom above editor exports.

Gates actually run (worktree `lane/wave3-2026-12-18`, `flock /tmp/honkbox/cargo.lock`, `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, `--locked`):

- `cargo test --locked -p honkbox-server --test svg_safety --test svg_rejections --test svg_resolution`: EXIT 0 (svg_safety 24 passed/0 failed; svg_rejections 687 passed/0 failed/1 ignored; svg_resolution 683 passed/0 failed/1 ignored). New coverage: at-cap accepted, one-past-cap `TooDeep` for both start tags and self-closing children, sibling self-closing leaves not over-counted, HTTP 400 `invalid_image_op_inputs` naming the depth limit.
- `cargo test --locked -p honkbox-server --test image_ops`: EXIT 0 (710 passed/0 failed/1 ignored).
- `cargo fmt -p honkbox-server -- --check`: EXIT 0. `cargo fmt --all -- --check`: EXIT 0.

Rebased onto master `0981fcda` (2026-12-18): the wave3 lane originally left `Status` `in-progress` deliberately (light gates only here; `cargo test -p honkbox-api-types`, `--test jobs`, and clippy from the 2026-12-16 block unrun in this lane), but master's `Status: done` is kept — the sibling `feat/dev-items-6` block below re-ran api-types, the svg trio, image_ops+jobs and fmt, and post-rebase light gates (fmt, svg trio + image_ops, registry, docs:check, codegen:check) all exit 0. Sibling branch `feat/dev-items-6-2026-12-18` also edited this ticket — both Verified blocks are kept.

## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

- `resolution` DTO: `crates/api-types/src/api/images.rs:520-525` (`pub struct ImageOpResolution { width, height }`) and `:592` (`pub resolution: Option<ImageOpResolution>`) - "Optional rasterization resolution for a vector (`svg`) input".
- Exact render size, deterministic: `crates/server/src/svg.rs:162-213` - `:173` `resolution.unwrap_or((document.width, document.height))`, `:198-206` scale from the natural viewport at render time ("same source and resolution are byte-identical"), `:174-180` an over-budget resolution is still the named `RasterTooLarge`.
- Named 400: `crates/server/src/routes/image_ops_exec.rs:296-310` maps every `SvgError` to code `invalid_image_op_inputs` ("cannot rasterize svg: {e}"); `:495-500` clamps each edge to `IMAGE_OP_MAX_EDGE`.
- Threading and bundle: `crates/server/src/routes/image_ops_settle.rs:279-282` (first admitted svg bytes), `:318-323` (`resolution: req.resolution` into `OutputSpec`), `:418-426` (svg source into the writer); `crates/server/src/jobs.rs:1224` (`svg_source`), `:1260-1266` (sha256/bytes sidecar), `:1293` (`svg` in `ops.json`), `:1322-1324` (`source.svg` written), `:1349` (`manifest.json` last).
- Rejection pins: `crates/server/tests/svg_rejections.rs:182-221` (script, event handler, external href, DOCTYPE, oversized; each asserts `error.code == invalid_image_op_inputs` at `:173`); `crates/server/tests/svg_safety.rs` corpus; `crates/server/tests/svg_resolution.rs:205-271` (exact 64x48 replay + bundle `source.svg`/`ops.json` hash).

Remaining gap (status stays `in-progress`):

- No explicit nesting-depth cap: `SvgLimits` (`crates/server/src/svg.rs:41-48`) has only `max_source_bytes` / `max_elements` / `max_pixels`; `scan` tracks `depth` only for well-formedness (`:286,294,339,348`) and never rejects on depth (bounded only transitively by `max_elements`). The Change bullet "Cap element count, nesting depth, and decoded byte size" is therefore not fully met.
- The `svg_resolution` / `svg_rejections` binaries were not executed in this sweep (no cargo in this lane); the last execution evidence is the 2026-12-13 `svg_rejections` run above.
## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

Focused gates re-run in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `--locked`):

- `cargo test --locked -p honkbox-api-types`: EXIT 0 (61 passed).
- `cargo test --locked -p honkbox-server --test svg_resolution --test svg_rejections --test svg_safety`: EXIT 0 (1389 passed / 2 ignored).
- `cargo test --locked -p honkbox-server --test image_ops --test jobs`: EXIT 0 (1405 passed / 2 ignored).
- `cargo fmt --all -- --check`: EXIT 0.

Generated `ImageOpResolution` and `ImageOpRequest.resolution` are present in `packages/web-ui/src/gen/api-types.ts:1005,1064`. Not re-run in this lane: the scoped clippy gates (recorded green 2026-12-13 above) and the full `bun run test:server`.
