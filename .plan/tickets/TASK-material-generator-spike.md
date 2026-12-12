# TASK: Material generator spike

<!-- markdownlint-disable MD013 MD060 -->

Status: in-progress
Priority: P3
Epic: epic-vector-materials
Owner: next-codegen
Acceptance: one local PBR generator path (ComfyUI nodes or Material Maker CLI) produces a valid map set for a named fixture; no route added yet.
Verification: opt-in local fixture; `bun run lint:rs`, `bun run deny`
Links: `.tmp/research/ReviewedCreative-TexturesMaterials.md`
Resources: per-test output dirs; process group killed in `finally`/drop

## Change

- Depends on `TASK-material-tool-capability-probe.md` and
  `TASK-material-map-validation.md`.
- Run through the external process supervisor; record version, license, argv,
  seed, and input hash in the sidecar.
- Compare structural validity only; no byte-equality claim.

## Acceptance detail

- [x] Run through the external process supervisor; record version, license, argv,
  seed, and input hash in the sidecar (plus per-map SHA-256 and generator
  version) in `crates/external-tools/src/material_generator.rs`.
- [x] Compare structural validity only; no byte-equality claim (`verdict` is
  `complete` only after every required role validates at matching dimensions;
  `byte_equality_claim: false`).
- [x] A failed or cancelled generation leaves no orphan process (shared
  supervisor deadline + cancel) and no partial map set advertised as complete
  (maps are staged, validated, then published; failures remove the staging
  directory and return a named error).

## Gates (2026-12-12)

Run in the worktree on the final committed code (env
`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, clang 23.1.6, vendor sync 0):

| Gate | Exit | Result | Log |
|---|---|---|---|
| `cargo test --locked -p honkbox-external-tools material_generator` | 0 | 8 passed / 0 failed / 1 ignored (`live_export`, opt-in via `HONKBOX_MATERIALMAKER_BINARY`/`_GRAPH`) | `.tmp/gates-r1.log` |
| `bun run deny` | 0 | licenses/bans/advisories clean | — |

Pre-existing reds, byte-identical to master and not branch-introduced:

- `bun run lint:padding`: 1 finding on
  `packages/web-ui/src/playground-checks.ts:268` (file untouched by this lane).
- `bun run lint:rs` is subsumed by the lane-wide server clippy finding
  `crates/server/src/llama_cli/tests.rs:417:25` (`clippy::useless_conversion`,
  local clippy 1.100 vs pinned 1.99; not a branch file, `.tmp/gates-c2.log`).

## Still outstanding

- The material generator argv has never been run against a real Material Maker
  CLI (`live_export` stays ignored without `HONKBOX_MATERIALMAKER_BINARY`).
