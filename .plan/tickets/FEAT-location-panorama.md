# FEAT: Location panorama job (text → equirect sky)

Status: in-progress
Priority: P1
Epic: epic-3d-capture
Owner: p1-lane
Acceptance: a prompt produces an equirect panorama artifact loop-lore can use as a sky; cheapest location value, one small model.
Verification: fixture prompt run; `cargo test --locked -p honkbox-server`
Links: `.tmp/research/gen-flows-props-characters-locations-2026-11-20.md` §3, `epic-cross-app-integration.md`
Resources: per-test tmp dirs; weights never committed

## Change

- `kind=location-panorama` supervised job: PanoDiT-class text→panorama
  (478 MB) or SD-based 360 pipeline; output equirect + preview + manifest
  (model rev, seed, sha chain).
- License gate first where the model is Tencent-community (territory +
  MAU); MIT panorama alternatives preferred if they verify.
- loop-lore consumes directly as sky/HDRI; no scene graph in v1.

## Acceptance detail

- Seam quality judged by loop-lore sky use, not by metric. Full scenegen
  stays in `FEAT-hunyuanworld-spike.md`.

## Outcome

written, UNVERIFIED (no build/test by operator order)

- `POST /v1/jobs/location-panorama` (`crates/server/src/routes/panorama.rs`):
  supervised job `kind=location_panorama` — one SD generation at 1024x512
  under the `sd` admission bucket (admit-then-register, registry token
  bridged into the pipeline cancel flag), then the CPU-side equirect pass
  (`routes/panorama/projection.rs`: wrap-around seam blend + box-filtered
  preview). No PanoDiT-class model is bundled: the method is the SD-based
  360 pipeline and the manifest says `method: sd_wrap_blend`,
  `panorama_model: none` — so no Tencent-community license question arises
  and no panorama model is claimed that did not run.
- Bundle, manifest-last: `final_00.png` (2:1 equirect),
  `panorama_preview.png` (256x128), `panorama.json` (projection, seed,
  model slug, backend, engine version, seam jump before/after,
  source -> equirect -> preview sha chain).
- DTOs in `crates/api-types/src/api/panorama.rs`;
  `packages/web-ui/src/gen/` untouched (codegen owed at finalization).
- Tests written, UNRUN: `crates/server/src/routes/panorama/projection_tests.rs`
  (4 unit tests), `crates/server/tests/location_panorama.rs` (4 contract
  tests: bundle + sha chain, byte-identical replay, named 400s, named 503).

Finalization commands:

- `cargo test --locked -p honkbox-server --test location_panorama`
- `cargo test --locked -p honkbox-server` (includes the projection unit tests)
- `cargo clippy --workspace --all-targets -- -D warnings`
- `bun run codegen` then `bun run codegen:check`

Known risks:

- Every `#[path]`-included test harness that mounts `routes.rs` now also
  compiles `routes/panorama.rs`; it only references modules those harnesses
  already include (`jobs`, `jobs_registry`, `admission`, `catalog`,
  `config`), but none of this was compiled.
- Seam quality is NOT judged here (the ticket leaves that to loop-lore sky
  use); the manifest only reports the wrap-around column jump.
- Poles are untreated (zenith/nadir pinching stays, `pole_treatment: none`).
- The SD source frame is not kept; only its sha256 is recorded.
- `JOB_KIND_LABELS` / `EXPECTED_JOB_KINDS` grew to 12 for the new kind (the
  pre-existing `command` kind is still absent from both, unchanged).
