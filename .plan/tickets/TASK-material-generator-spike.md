# TASK: Material generator spike

<!-- markdownlint-disable MD013 MD060 -->

Status: in progress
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
- [x] A failed or timed-out generation leaves no orphan process past the
  deadline (cancel is marker-only; see module doc) and no partial map set advertised as complete
  (maps are staged, validated, then published; failures remove the staging
  directory and return a named error).

## Gates (2026-12-12)

Run in the worktree on the final committed code (env
`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, clang 23.1.6, vendor sync 0):

| Gate | Exit | Result | Log |
|---|---|---|---|
| `cargo test --locked -p honkbox-external-tools material_generator` | 0 | 8 passed / 0 failed / 1 ignored (`live_export`, opt-in via `HONKBOX_MATERIALMAKER_BINARY`/`_GRAPH`) | `.tmp/gates-r1.log` |
| `cargo test --locked -p honkbox-external-tools --lib external_process` | 0 | 4 passed / 0 failed (supervisor re-verified on the rebased tip) | `.tmp/reb2-ext-process.log` |
| `bun run deny` | 0 | licenses/bans/advisories clean | — |
| `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` | 0 | clean | `.tmp/prep-ext-tools-clippy.log` |
| `cargo fmt --all -- --check` | 0 | clean | — |
| `bun run lint:padding` | 0 | clean | — |
| `bun run size` | 0 | within budgets | — |
| `bun run test:unit` | 0 | 265 passed / 0 failed | — |
| `bun run codegen:check` | 0 | no drift | — |
| `bun run plan:index:validate` | 0 | valid | — |

Rebased onto master `b3e40621` (which fixed the server clippy `useless_conversion` and lint:padding findings, then landed the 2026-12-12 review fixes through `839a3dea` — server downloads/routes, workers + `external_process` pipe draining/`kill_group`, web/ci/workflow, docs, sd-core/server clippy, web tests — plus three follow-up plan/llm-worker commits); all gates re-run green on the rebased tip.

## Still outstanding

- The material generator argv has never been run against a real Material Maker
  CLI (`live_export` stays ignored without `HONKBOX_MATERIALMAKER_BINARY`).
- argv flag spelling `--export-material` is UNVERIFIED-REAL-CLI (no binary
  available to probe at patch time; spelling follows upstream/lib.rs
  `probe_materialmaker`). Verify at mount/wiring time.
