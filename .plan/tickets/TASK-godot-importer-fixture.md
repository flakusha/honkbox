# TASK: Godot importer fixture

Status: in-progress
Priority: P2
Epic: epic-game-engine-export
Owner: unassigned
Acceptance: a minimal Godot `plugin.cfg` + `EditorImportPlugin` reads a honkbox bundle manifest, validates checksums, and instantiates a resource in a throwaway project.
Verification: `godot --headless --path <proj> --import` (external fixture); no honkbox code gate
Links: `.tmp/research/ReviewedExpansion-GameEnginePlugins.md` §Suggested next steps
Resources: throwaway Godot project and import cache per test; no shared engine install state

## Change

- Owned by the engine lane (loop-lore or a separate engine-tools repo); honkbox
  learns no GDScript and ships no editor binary.
- Register `.honkbox.json`/manifest extension via `add_import_plugin()`;
  `_import()` produces a Godot resource and validates checksums from the bundle
  manifest — the single contract, not duplicated validation in Rust.
- Keep `TASK-engine-bundle-verification.md` as the honkbox-side acceptance gate.

## Acceptance detail

No engine SDK or plugin code enters honkbox; a malformed checksum fails the
Godot import with a named error.

## Outcome

Written, UNVERIFIED (no build/test by operator order). Additive only:
`crates/server/assets/godot-bundle-importer/` (`plugin.cfg`,
`honkbox_bundle_import.gd` `EditorImportPlugin` reading the manifest and
SHA-256-checking every listed file via `HashingContext` before
instantiating the GLB, `sample/` bundle with real hash rows, README) and
`crates/server/tests/godot_importer_fixture.rs` (plugin.cfg parse with
entry-script pin, importer checksum-contract pins, sample manifest parse +
base64-GLB decode-to-hash proof + full `verify_bundle` on a temp copy).
Verify with: `cargo test --locked -p honkbox-server --test
godot_importer_fixture`, `bun run check`. Risks: GDScript written from the
Godot 4 API surface without an editor run (`godot --headless --import` is
the opt-in live check in the verification ticket); scene GLB is a minimal
synthetic container, not a real export.
