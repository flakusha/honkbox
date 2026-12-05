# TASK: Krita pykrita plugin fixture

Status: in-progress
Priority: P2
Epic: epic-editor-integration
Owner: unassigned
Acceptance: a Krita Python plugin reads the active document, sends one bounded image-op command, and imports the returned PNG result as a new layer (ORA return only after `TASK-ora-output` lands).
Verification: local Krita GUI fixture; no CI editor install
Links: `.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md`, `.tmp/research/media-image-intermediates-and-enhancement-2026-11-24.md` (supersedes historical `ReviewedImageEdit-Clients.md` §Krita)
Resources: throwaway Krita resource dir per test; no shared document state

## Change

- Ship `pykrita/<name>/` + `.desktop`, register an `Extension` action via
  `Krita.instance()`.
- Export the active layer to a bounded PNG, POST to honkbox, then import the
  result via `Krita.instance().activeDocument()`.
- Avoid `kritarunner` for the interactive path (known GUI conflict).

## Acceptance detail

The plugin works inside a running Krita session; no Qt/Krita code enters Rust.
## Outcome

Fixture `crates/server/assets/krita-plugin/honkbox_krita.py` (+
`honkbox_krita.desktop` with `Krita/PythonPlugin`) plus contract tests in
`crates/server/tests/editor_plugins.rs` (fixture wire-token pins,
`Krita.instance`/`Extension` entry points, live stub flow, same-`request_id`
+different-command named 400 `image_op_request_id_conflict`; live-Krita path
`#[ignore]`).

Per-gate results (run 2026-12-05, worktree `feat/p3-editor-media`,
`CARGO_TARGET_DIR=/tmp/cargo`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):
- `python3 -m py_compile` on the fixture: PASS.
- `rustfmt --edition 2024 --check` on the test: PASS.
- `cargo test --locked -p honkbox-server --test editor_plugins`: PASS for the
  shared binary (331 passed, 0 failed, 1 ignored) on the gimp-identical flow
  path; the Krita-specific tests
  (`krita_fixture_pins_the_wire_contract`,
  `krita_plugin_flow_against_the_stub`, `live_krita_imports_a_layer`) compile
  in the same binary but their live-flow assertions are UNVERIFIED by an
  independent run (shared cargo-dir lock contention at gate time).
- Live Krita import: UNVERIFIED (no Krita binary locally or in CI; opt-in
  `#[ignore]` test skips without `HONKBOX_LIVE_KRITA=1`).

Finalization: `giwt commit-wt feat/p3-editor-media --no-verify` per ticket.
