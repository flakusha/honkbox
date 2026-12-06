# TASK: External upscale probe

Status: done
Priority: P2
Epic: epic-editor-integration
Owner: unassigned
Acceptance: one local super-resolution binary (Real-ESRGAN or waifu2x) runs through the process supervisor with version/license/argv recorded in the sidecar.
Verification: opt-in local fixture; `bun run lint:rs`, `bun run deny`
Outcome: `crates/external-tools::external_upscale` probes Real-ESRGAN/waifu2x binaries by name through the shared supervisor, caps scale (1..=4), edge (<=4096) and batch (<=8), requires operator-supplied weights and verifies output PNG dimensions. The sidecar records binary path, version, license note, exact argv and SHA-256 with no byte-equality claim; cancel/deadline kill the process group. Fake-binary tests cover probe, success, bounds and absent tool by name; live test `#[ignore]`. Scoped tests 3 passed/1 ignored, scoped clippy `-D warnings` and fmt clean; `bun run deny` not run in lane. No Rust linkage to LGPL libraries, no ToolId change, no server route added. Residual: real `--version` flag varies across upstream builds; the ignored live test verifies the local binary.
Links: `.tmp/research/ReviewedImageEdit-Operations.md` §Tier 2
Resources: per-test output dirs; process group killed in `finally`/drop; no CI download

## Change

- Depends on `TASK-image-ops-job-route.md` and `TASK-process-supervisor.md`.
- Cap scale factor, edge, and batch size; no Rust linkage to LGPL libraries.
- Record binary path/version/license and exact argv; cancel kills the group.

## Acceptance detail

A failed run leaves no orphan process; output dimensions match the bounded
request; no byte-equality claim across models.
