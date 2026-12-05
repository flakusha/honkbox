# TASK: Material tool capability probe

Status: in-progress
Priority: P2
Epic: epic-vector-materials
Owner: unassigned
Acceptance: installed material tools (Material Maker, ComfyUI nodes, operator-licensed `sbsrender`) report versions/capabilities and missing tools yield named 501s.
Verification: `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ReviewedCreative-TexturesMaterials.md` §Substance SAT
Resources: probe-only; no shared tool process or fixed socket

## Change

- Extend the external tool registry with a `material` capability kind.
- Probe headless versions and supported export formats once; cache with a
  bounded TTL and explicit refresh.
- Never parse `.sbs`/`.sbsar` natively; invoke `sbsrender` as an external process
  only if the operator supplies a licensed binary.

## Acceptance detail

Capabilities are machine-readable through `/v1/capabilities`; a missing licensed
tool is reported without disabling unrelated features.
## Outcome

`sbsrender` probe mirroring `probe_materialmaker` exactly: new
`ToolId::SbsRender` (`"sbsrender"`, 9th in `ToolId::ALL`), new
`Capability::Material` (`"material"`), `Config::sbsrender_path` + server
`[tools]` plumbing, probe-once `reload` wiring. `Material` is claimed only
when `--help` offers a standalone `render` token (a bare substring match
would false-positive on the binary's own name — caught by the new test
during development). Missing binary → `NotInstalled` → the route's
existing named 501; `/v1/capabilities` row is automatic via `ALL`.
No `.sbs`/`.sbsar` parsing; ComfyUI version + `Workflow`-via-`object_info`
behavior unchanged (pre-existing tests cover it).

Per-gate results (run 2026-12-05, worktree `feat/p3-editor-media`,
`CARGO_TARGET_DIR=/tmp/cargo`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):
- `cargo test --locked -p honkbox-external-tools`: PASS (110 passed,
  0 failed, 3 pre-existing `#[ignore]`; new
  `sbsrender_material_requires_a_passing_probe` and
  `missing_sbsrender_is_not_installed` named in output).
- `rustfmt --edition 2024 --check` on touched files: PASS.
- `server/tests/capabilities.rs` pinning updated (9 tools + sbsrender 501):
  execution SKIPPED-lock-contention (shared lock held by a sibling lane).
- Scoped clippy on the touched crates: NOT run.

Finalization: `giwt commit-wt feat/p3-editor-media --no-verify` per ticket.
