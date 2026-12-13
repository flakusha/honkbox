# BUG: unused honkbox-ash-backend workspace dependency warns on every cargo run

Status: done (2026-12-13)
- Verified: all-manifest grep (no workspace=true consumer) + `cargo metadata --no-deps` jq (sole dependent honkbox-server, `uses_workspace=false`) before and after; post-removal metadata exit 0 with empty stderr; `cargo check --locked -p honkbox-server` exit 0, no unused-workspace-dep warning in log; Cargo.lock unchanged (giwt git diff --stat shows no Cargo.lock) — the workspace entry was never a resolved edge. `bun run plan:index:validate` PASS (33 epics / 509 tickets).
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: the `[workspace.dependencies]` entry `honkbox-ash-backend = { path = "crates/ash-backend" }` is removed because no member consumes it via `workspace = true`; `cargo metadata` and a scoped `cargo check` stay green, and the Cargo.lock effect (expected: none, since the only dependent already resolves by explicit path) is recorded honestly.
Verification: all-manifest grep + `cargo metadata --no-deps` (jq shows server dep `uses_workspace=false`); `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo check --locked -p honkbox-server` scoped; `bun run plan:index:validate`.
Links: `Cargo.toml:65`; `crates/server/Cargo.toml:95,126-131`; `.tmp/intercom/WORKORDER-defects-doc-dep-size-2026-12-12.md`.
Resources: none.

## Evidence

- Root `Cargo.toml:65` declares the workspace dependency; an all-manifest grep finds no `honkbox-ash-backend = { workspace = true }` consumer.
- `cargo metadata --no-deps` (jq): sole dependent is `honkbox-server` with `uses_workspace=false` — `crates/server/Cargo.toml:95` declares `{ path = "../ash-backend", optional = true }` directly, and its `ash-*` features forward to `honkbox-ash-backend/ash-*` without needing the workspace entry.
- The crate remains a workspace member via `members = ["crates/*"]`, so `-p honkbox-ash-backend` invocations are unaffected.

## Fix

Remove the single workspace.dependencies line; verify metadata + scoped check green and record the lock diff.


git issue: a4dde17
