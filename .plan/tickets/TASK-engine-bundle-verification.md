# TASK: Engine bundle verification fixtures

Status: blocked (header corrected 2026-12-18: the 2026-11-20 note and the 2026-12-13 Verified section both keep this blocked on the external pinned-SDK acceptance; the offline suite is green)
Priority: P2
Epic: epic-game-engine-export
Owner: unassigned
Acceptance: one exported bundle imports headlessly in Godot and validates against the Bevy extension allowlist; Ren'Py distribution build exercised with a pinned SDK.
Verification: `gltf-transform inspect/validate`, `godot --headless --path <proj> --import`, Ren'Py `launcher distribute` (all external to honkbox)
Links: `.tmp/research/ReviewedFullCycle-GameEngines.md`
Resources: throwaway engine projects and temp export dirs per test; no shared engine install state

## Change

- Fixture bundle from `FEAT-game-engine-export-bundles.md` (GLB + PBR maps +
  manifest) imported with `godot --headless --import`; assert clean import.
- Validate Bevy profile extension allowlist (no Draco/meshopt/
  `KHR_animation_pointer`/`KHR_gaussian_splatting`).
- Ren'Py CLI is unstable across releases — pin SDK and probe `--help` before
  `launcher distribute`.

## Acceptance detail

Verification is external to honkbox; no engine SDK, build command, or MCP
concept enters honkbox code or DTOs.

## Verification Notes (2026-11-20)

Status remains `proposed`: external-fixture acceptance is not satisfiable here.
`which godot godot4 renpy gltf-transform unirig` finds only `/usr/bin/godot`;
Ren'Py, gltf-transform and UniRig are absent. No engine project, SDK pin, or
external command was added to honkbox code or DTOs. Keep the ticket blocked
until a pinned Ren'Py SDK and the Bevy allowlist checker are available; Godot
presence alone is not enough for the stated acceptance.

## Outcome

Written, UNVERIFIED (no build/test by operator order). Additive only:
`check_import_layout` in `crates/server/src/engine_bundle.rs` (project.godot
presence + manifest verification, no engine binary) and
`crates/server/tests/engine_bundle_verify.rs`: Bevy allowlist pinned by
name + end-to-end verify, denied-extension refusal, complete-project
import-shaped check, missing-project-file naming, and one `#[ignore]`
opt-in live `godot --headless --path <proj> --import` test (skip-ok without
a binary). Verify with: `cargo test --locked -p honkbox-server --test
engine_bundle_verify` (+ `-- --ignored` with `godot` on PATH for the live
import), `bun run check`. Risks: minimal-GLB import success and
`gltf-transform`/Godot CLI flag spellings assumed from docs, not observed;
no RenPy/SDK pinning here (external to honkbox per the ticket).

## Verified (2026-12-13, lane feat/next-lane-b-2026-12-13, worktree base master 77e54ec5)

- `cargo test --locked -p honkbox-server --test engine_bundle_verify`: EXIT 0 (11 passed / 2 ignored; the ignored tests are the opt-in live `godot --headless` import and external-engine checks, still requiring pinned SDKs per the ticket).
- `cargo fmt --all -- --check`: EXIT 0.
- 2026-12-13 follow-up: `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0 (no findings); `bun run codegen:check` EXIT 0 with zero `packages/web-ui/src/gen/` drift.
- Offline verify suite is executed and green (11 passed / 2 ignored); the external acceptance (Godot import verdict, RenPy pinned-SDK distribute, gltf-transform validate) remains open and unexecuted here, so the ticket stays blocked per its own 2026-11-20 note.

## Read-verified 2026-12-18 (no gates run)

- Implementation and tests present on branch `fix/verify-grid-replay-2026-12-18`: `check_import_layout` (`crates/server/src/engine_bundle.rs:306`); named tests in `crates/server/tests/engine_bundle_verify.rs` — `exported_bundle_verifies_against_bevy_allowlist` (:118), `denied_extension_fails_bevy_verification` (:144), `import_shaped_check_accepts_a_complete_project` (:160), `import_shaped_check_names_a_missing_project_file` (:177), opt-in `#[ignore]` `live_godot_headless_import` (:196, skip-ok without a Godot binary).
- No checkbox list in this ticket; the Status header now reads `blocked`, matching the ticket body. The 2026-12-13 gate record (suite + fmt + clippy + codegen EXIT 0) is the branch-carried evidence; no new run claimed by this lane.

Owed gates for any future re-verify (exact commands):

    cargo test --locked -p honkbox-server --test engine_bundle_verify
    cargo clippy --locked -p honkbox-server --all-targets -- -D warnings
    bun run codegen:check
