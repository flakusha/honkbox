<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Every adopted sidecar records its version and binary sha256

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P1
Epic: epic-external-tools
Owner: unassigned
Acceptance: each already-adopted sidecar's exact version and binary sha256 appear in the job manifest beside the artifact, the pinned unit is an immutable artefact rather than a floating tag, and no sidecar becomes a CI dependency.
Verification: `cargo test --locked -p honkbox-external-tools`, `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`
Links: `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (top-5 #4), `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (§17 packaging), `.tmp/research/procedural-modeling-existing-solutions-and-plugins-2026-12-13.md` (§7.1, §8(a)), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C36), `crates/api-types/src/api/jobs_3d.rs:76-92`, `crates/external-tools/src/model_bundle.rs:215-295`, `.plan/tickets/TASK-model-bundle-validation.md:10`, `.plan/tickets/TASK-blender-retopology-and-optimization-adapter.md:89-92`
Resources: fake sidecar binaries with recorded digests; no real tool download in CI

## Context

`[FACT]` `jobs_3d.rs:76-92` already records Blender's version and `recipe_sha256`, and
`TASK-model-bundle-validation.md:10` records the external `gltf-transform` version — the missing half is the
**binary sha256** and coverage of every adopted sidecar. `[FACT]`
`TASK-blender-retopology-and-optimization-adapter.md:89-92` keeps meshoptimizer and gltf-transform research-only
("version not pinned; no named consumer or fixture"), so this ticket must **not** adopt gltfpack or any new
sidecar.

## Change

- Record each adopted sidecar's exact version plus its binary sha256 in the job manifest, next to the artifact.
- The pinned unit is an immutable artefact, never a floating tag.
- Sidecars are never a CI dependency: any test needing one stays `#[ignore]`d or tool-probe-gated, as
  `model_bundle.rs:215-295` already does.
- A sidecar failure maps onto existing named reject codes.

## Acceptance criteria

- [x] Every adopted sidecar's exact version and binary sha256 appear in the job manifest beside the artifact.
- [x] The pinned unit is an immutable artefact; a floating tag is refused.
- [x] No sidecar becomes a CI dependency: a test needing one is `#[ignore]`d or tool-probe-gated.
- [x] A sidecar failure maps onto an existing named reject code, not a new taxonomy.
- [x] No `bitexact` claim is made for any sidecar path (`contract` at most).
- [x] No new sidecar is adopted — in particular not gltfpack or meshoptimizer.

## Verified (2026-12-14)

Branch `feat/sidecar-pin-digest-manifest-2026-12-14` (worktree
`tree/feat-sidecar-pin-digest-manifest-2026-12-14`, cut from master `46cb0922`).
New module `crates/external-tools/src/sidecar_pin.rs` (re-exported from `lib.rs`):
`SidecarPin` (`tool`, `version`, `binary_sha256`, `determinism_class`), `PinError`
(`Unavailable` / `FloatingPin` / `Io`), `pin_sidecar`, `pin_or` (maps a pin failure
onto the caller's existing error taxonomy), `validate_immutable_version`,
`resolve_binary` (explicit path canonicalized, bare name via `PATH`),
`hash_binary_streaming` (64 KiB chunks, never `fs::read` on a 300 MB binary), and
`SIDECAR_DETERMINISM_CLASS = "contract"`.

Adopted sidecars pinned (all in `crates/external-tools/src/`):

- `model_bundle.rs` — `gltf-transform` → `validation.json` `validator.{version,binary_sha256,determinism_class}`
- `blender_assets.rs` — `blender` → `AssetManifest.sidecar` + `BakeManifest.sidecar` (`Option<SidecarPin>`, serde default/skip)
- `texture_postprocess.rs` — `oiiotool` + `maketx` → `PostprocessManifest.sidecars: Vec<SidecarPin>`
- `imagemagick.rs` — `imagemagick` → contact-sheet sidecar `tool.*`
- `external_edit.rs` — `ffmpeg` → `edit-sidecar.json` `tool.*`
- `external_upscale.rs` — `real-esrgan` / `waifu2x` → upscale sidecar `tool.*`
- `material_generator.rs` — `material-maker` → material sidecar `tool.*`
- `splat_turntable.rs` — `vkgs` → `tool.*`; `ffmpeg` pack step best effort → `pack.*` (never a CI dep)
- `svg_generator.rs` — `potrace` → svg sidecar `tool.*`
- `scene_render.rs` — `blender` → replay record `tool_pin` (loop-driven runs)
- `sherpa_diar.rs` — adapter binary `binary_sha256` + `determinism_class` (no version flag on the adapter; `model_version` stays the recorded version identity)
- `polyhaven.rs` — `curl` → seed manifest `tool.*`
- `blender_rigging.rs` — `blender` → rig `manifest.json` `tool.*`

Checked, deliberately not pinned: `openscad.rs` and `shader_validate.rs` probe
only and write no manifest/sidecar; `critique.rs` `EnginePins` keeps its closed
schema untouched; `blender_addons.rs` reads Blender's own add-on manifests and
writes none. No new sidecar adopted (gltfpack/meshoptimizer stay research-only);
`model_bundle.rs` `DENIED_BY_DEFAULT` untouched; no new dependencies.

Gates (worktree-local `target/`, all `env -u CARGO_TARGET_DIR`):

- `cargo fmt --all -- --check` — exit 0
- `cargo test --locked -p honkbox-external-tools` — exit 0: lib 217 passed /
  0 failed / 13 ignored, integration `scene_spec` 5 passed / 0 failed (new
  deterministic fake-binary tests: `SidecarPin` unit tests incl. symlink
  resolution, byte-flip digest change, floating-tag refusals, `pin_or` mapping;
  per-module assertions that the real fake-binary SHA-256 and
  `determinism_class: "contract"` appear in the manifest; floating-pin refusal
  tests in `model_bundle` (`ValidationError::Validator`) and `blender_assets`
  (`AssetError::Failed`))
- `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` — exit 0
- `bun run size` — exit 0 (`sidecar_pin.rs` 200 lines)
- `bun run plan:index:validate` — exit 0 (34 epics / 539 tickets)
- `cargo check --locked -p honkbox-server --no-default-features --test blender_jobs` — exit 0

Server fallout: three struct literals updated (`sidecar: None` /
`sidecars: Vec::new()`): `crates/server/src/routes/blender_exec/tests.rs` (2×
`AssetManifest`), `crates/server/src/routes/texture_postprocess/tests.rs` (1×
`PostprocessManifest`). `bun run test:server` was NOT run (heavy); the ticket
stays `in-progress` until `cargo test --locked -p honkbox-server --test
blender_jobs` and `bun run test:server` confirm green on the merged tree. No
`BlenderJobCompletion` DTO change was needed: the manifests' new fields are
additive and serde-skipped when absent.

## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

Pre-existing flaky `sidecar_pin` test race fixed in
`crates/external-tools/src/sidecar_pin/tests.rs` (no `sidecar_pin.rs` change):
`fake_binary` (:14-28) named files by `sha_fingerprint(body)` alone, so
`a_real_file_yields_its_own_sha256_and_the_contract_class` (:42) and
`flipping_one_byte_changes_the_digest` (:66, rewriting the file at :70)
shared one path and raced under parallel execution. Each call now appends a
process-wide `AtomicU64` counter (:6, :15, :20-24), keeping the fingerprint.
No assertion weakened, no test removed or ignored, no global lock.

Gates (shared `CARGO_TARGET_DIR=/tmp/cargo-honkbox`):

- `cargo test --locked -p honkbox-external-tools sidecar_pin` x3 - exit 0 each; `test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 244 filtered out` (plus the two 0-test integration binaries).
- `cargo fmt --all -- --check` - exit 0.

Remaining gap (broader than this race; status left `in-progress`): the
ticket verification still owes `cargo test --locked -p honkbox-server --test
blender_jobs` and `bun run test:server` green on the merged tree, as recorded
in the 2026-12-14 block.

## Non-goals

- No new external tool, no installer or package manager, no pinned version for a research-only candidate.
