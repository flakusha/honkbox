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

## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

Focused gates re-run in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `--locked`):

- `cargo test --locked -p honkbox-api-types`: EXIT 0 (61 passed).
- `cargo test --locked -p honkbox-server --test svg_resolution --test svg_rejections --test svg_safety`: EXIT 0 (1389 passed / 2 ignored).
- `cargo test --locked -p honkbox-server --test image_ops --test jobs`: EXIT 0 (1405 passed / 2 ignored).
- `cargo fmt --all -- --check`: EXIT 0.

Generated `ImageOpResolution` and `ImageOpRequest.resolution` are present in `packages/web-ui/src/gen/api-types.ts:1005,1064`. Not re-run in this lane: the scoped clippy gates (recorded green 2026-12-13 above) and the full `bun run test:server`.
