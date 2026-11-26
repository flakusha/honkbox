# LANE: 3d-model-representations — 2026-12-02

Owner: advance-3d-representations
Worktree: `/home/flak/git-ai/honkbox/tree/3d-model-representations`
Branch: `3d-model-representations`
Scope: ONE CPU-only typed-format slice — restore the missing GLB/PLY/splat/SPZ structural-gate child modules under `crates/server/src/model_formats/` so `TASK-model-format-validation`'s fixture-free test corpus (`crates/server/tests/model_formats.rs`) compiles and runs here. No master, no other worktree, no new deps, no network/GPU/model fixtures.

## Intake findings

- `research-next-steps` §1 row 5: TRELLIS.2/CadQuery/video/music spikes need external fixtures/models/licence decisions → excluded.
- Worktree's `crates/server/src/model_formats.rs` facade (identical to master's) declares four `#[path]` child modules under `model_formats/`; those four files were absent in this worktree, so the gate and its hand-built-byte tests could not compile here.
- `crates/server/tests/model_formats.rs` in this worktree is byte-identical to master's and builds all fixtures as `Vec<u8>` — no downloads, no model files, no GPU.

## Integration findings during validation

- More dropped split children than the gate itself: `downloads/{fetch,manager,metrics,resume,sidecars,state}.rs` and `formats/{capabilities,identify,kind,registry,tests}.rs` were absent too. Restored byte-identical copies from the repo's master worktree (both facades are identical here) so `cargo fmt` resolves every `#[path]` include.
- No `vendor/` in this linked worktree; `.gitignore` says worktrees link it. Created the gitignored symlink `vendor -> ../../vendor` as local-only build scaffolding (never staged).

## Claim

- `crates/server/src/model_formats/{common,glb,ply,splat_spz}.rs`
- `crates/server/src/formats/{capabilities,identify,kind,registry,tests}.rs`
- `crates/server/src/downloads/{fetch,manager,metrics,resume,sidecars,state}.rs`
- `.tmp/intercom/LANE-3d-representations-2026-12-02.md`

## Final validation (resume lane, 2026-12-03)

After rebasing onto master `7a304cc`, these child modules are tracked on master; the branch's slice is complete upstream. Re-verified with the shared target dir and scoped commands (`flock /tmp/cargo/serialize.lock`, `CARGO_TARGET_DIR=/tmp/cargo`): `cargo fmt --all -- --check` 0; `cargo clippy -p honkbox-server --all-targets -- -D warnings` 0; `cargo test --locked -p honkbox-server --test model_formats` 0 (25 passed, 0 failed). No DTO change → no `codegen:check`.
