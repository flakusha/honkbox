# TASK: GIMP 3 Python plugin fixture

Status: in-progress
Priority: P2
Epic: epic-editor-integration
Owner: unassigned
Acceptance: a GIMP 3 Python plug-in sends one bounded image-op command to honkbox and inserts the returned PNG as a new layer (ORA return only after `TASK-ora-output` lands).
Verification: local GIMP 3 fixture; no CI editor install
Links: `.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md`, `.tmp/research/media-image-intermediates-and-enhancement-2026-11-24.md` (supersedes historical `ReviewedImageEdit-Clients.md` §GIMP 3)
Resources: throwaway GIMP profile and image per test; no shared PDB instance

## Change

- Register a `Gimp.ImageProcedure`, use `Gegl.init(None)` for non-interactive runs.
- POST a small PNG data URI with bearer auth; poll the job and insert result as
  a new layer.
- Do not link `libgimp` from Rust or automate the GUI.

## Acceptance detail

Cancel in GIMP propagates to the honkbox job; the plugin shows named errors for
unknown ops and auth failure.
## Outcome

Fixture `crates/server/assets/gimp-plugin/honkbox_gimp.py` (GIMP 3
`ImageProcedure` + `Gegl.init`, bounded resize, bearer auth, digest-verified
PNG return, cancel path) plus contract tests in
`crates/server/tests/editor_plugins.rs` (fixture wire-token pins, live stub
flow, unknown-op 400; live-GIMP path `#[ignore]`).

Per-gate results (run 2026-12-05, worktree `feat/p3-editor-media`,
`CARGO_TARGET_DIR=/tmp/cargo`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):
- `python3 -m py_compile` on the fixture: PASS.
- `rustfmt --edition 2024 --check` on the test: PASS.
- `cargo test --locked -p honkbox-server --test editor_plugins`: PASS
  (331 passed, 0 failed, 1 ignored `live_gimp_inserts_a_layer`; includes
  `gimp_fixture_pins_the_wire_contract`,
  `gimp_plugin_flow_against_the_stub`, `unknown_editor_op_is_a_named_400`).
- Cancel propagation: covered by the existing `image_ops.rs` cancel test;
  the plug-in cancel path is source-pinned only here.
- Live GIMP insertion: UNVERIFIED (no GIMP 3 binary locally or in CI;
  opt-in `#[ignore]` test skips without `HONKBOX_LIVE_GIMP=1`).

Finalization: `giwt commit-wt feat/p3-editor-media --no-verify` per ticket.
