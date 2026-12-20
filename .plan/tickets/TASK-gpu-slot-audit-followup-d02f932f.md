# TASK: GPU-slot audit follow-up for commit d02f932f

Status: done
Priority: P2
Epic: none
Owner: unassigned
Acceptance: the changes of commit `d02f932f` (branch `fix/check-reds-2026-12-19`) are either landed on master or explicitly superseded, with `bun run audit:gpu-slot` exit 0 and the `rust-text`/`audit-gpu-slot` bun tests green; the `e2e_model_discovery` cargo gates are rerun once the pre-existing download-profile compile drift is resolved.
Verification: `bun run audit:gpu-slot`; `bun test scripts/lib/rust-text.test.ts scripts/audit-gpu-slot.test.ts`; `cargo test --locked -p honkbox-server --test e2e_model_discovery`; `cargo clippy --locked -p honkbox-server --test e2e_model_discovery -- -D warnings`.
Links: `.tmp/intercom/FIXED-check-reds-gpu-slot-2026-12-19.md:33`; `scripts/audit-gpu-slot.ts`; `scripts/lib/rust-text.ts:6-10`; `scripts/lib/rust-text.test.ts:62-70`; `crates/server/tests/e2e_model_discovery.rs:99-106,218`; commit `d02f932f` on `fix/check-reds-2026-12-19`; `.plan/tickets/TASK-gpu-slot-audit-hook.md` (done, does not own this follow-up).
Resources: none beyond the normal bun/cargo test targets; no GPU, model, network or database.

## Context

Commit `d02f932f` ("test(server): serialize e2e model discovery GPU requests",
branch `fix/check-reds-2026-12-19`, 3 files +24/-2) cleared the
`audit:gpu-slot` finding for `e2e_auto_discovery_catalog_and_stub_exercise`
by adding the sibling `SLOT_LOCK` pattern, and fixed a real checker defect in
`scripts/lib/rust-text.ts` (`STR_RE` could not parse a `\`-newline line
continuation, so lock detection was blind in that file) with a regression test.
It has no owning ticket: `TASK-gpu-slot-audit-hook.md` is already done and
covers the audit hook itself, not this follow-up commit.

The commit's own cargo gates were left red for a pre-existing reason: the
branch predates the `DownloadRequest.profile` wiring, so
`--test e2e_model_discovery` fails to compile at six `DownloadRequest`
initializer sites outside the commit's files
(`FIXED-check-reds-gpu-slot-2026-12-19.md:50-62`).

## Change

- Land `d02f932f` (or an equivalent) on master once the download-profile drift
  is resolved, or record an explicit supersede decision.
- Keep `audit:gpu-slot` at exit 0 and both bun test files green.
- Rerun the two `e2e_model_discovery` cargo gates after the drift fix.

## Acceptance criteria

- [x] `bun run audit:gpu-slot` exits 0 — observed EXIT 0 in lane worktree `tree/lane-wave16-2026-12-20` (branch `lane/wave16-2026-12-20`, base `c240d29d`); not yet on master.
- [x] `bun test scripts/lib/rust-text.test.ts scripts/audit-gpu-slot.test.ts` passes, including the line-continuation regression test — 31 pass / 0 fail across 2 files, EXIT 0.
- [x] `cargo test --locked -p honkbox-server --test e2e_model_discovery` compiles and passes after the download-profile drift is resolved. ~~NOT RUN: both cargo gates (`cargo test` and `cargo clippy --locked -p honkbox-server --test e2e_model_discovery -- -D warnings`) were deliberately NOT run in this lane and are deferred to finalization.~~ Correction 2026-12-20 (worktree `tree/fix-server-followups-2026-12-20`, branch `fix/server-followups-2026-12-20`, base master `262b5947`): `cargo test --locked -p honkbox-server --test e2e_model_discovery` EXIT 0 (686 passed / 0 failed / 1 ignored); `cargo clippy --locked -p honkbox-server --test e2e_model_discovery -- -D warnings` EXIT 0. First `cargo test` attempt hit environment ENOSPC (`/tmp` zram 88%, error 28) and passed on retry with no code change.
- [x] `d02f932f`'s changes are on master or explicitly superseded. Equivalent changes exist on the old branch `fix/check-reds-2026-12-19` (commit `d02f932f`) and are reimplemented on `lane/wave16-2026-12-20`, which supersedes `d02f932f` on landing. No master landing is claimed. Correction 2026-12-20: the equivalents are now on master — `crates/server/tests/e2e_model_discovery.rs` has `SLOT_LOCK` (introducing commit `ddb94d45`, `git log -1 --format=%h -S SLOT_LOCK`) and `scripts/lib/rust-text.ts:10` has the continuation-tolerant `STR_RE` (`\\[\s\S`).

## Outcome (wave16)

Implemented on `lane/wave16-2026-12-20` (base `c240d29d`), three files:

- `scripts/lib/rust-text.ts` — `STR_RE` now uses `\\[\s\S]` so a `\`-newline continuation inside a Rust string literal still parses (`.` never matches `\n`), and blanked string literals keep their newlines (`str.replace(/[^\n]/g, " ")` instead of `" ".repeat(str.length)`) so length and line numbers stay stable.
- `scripts/lib/rust-text.test.ts` — one new regression test inside `describe("blank")`: a literal containing a backslash immediately followed by a newline is blanked as one literal, output length and newline count are preserved, and the comment/code after the continuation still blanks correctly.
- `crates/server/tests/e2e_model_discovery.rs` — `use std::sync::{Arc, LazyLock, RwLock};`, module-scope `static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));` (mirroring `discovery_inference.rs`), and `let _slot = SLOT_LOCK.lock().await;` immediately after `TestServer::start` inside `e2e_auto_discovery_catalog_and_stub_exercise`, so the guard covers every subsequent GPU-contending request. No parallelism weakened, no exemptions added.

Light gates observed in `tree/lane-wave16-2026-12-20`:

- `bun run audit:gpu-slot` — EXIT 0 (`OK: every GPU-requesting test is serialized by a lock`).
- `bun test scripts/lib/rust-text.test.ts scripts/audit-gpu-slot.test.ts` — EXIT 0 (31 pass, 0 fail, 2 files).
- `bun run plan:index:validate` — EXIT 0 (`ok: validated 34 epics and 556 tickets`).
- `git diff --check -- scripts/lib/rust-text.ts scripts/lib/rust-text.test.ts crates/server/tests/e2e_model_discovery.rs .plan/tickets/TASK-gpu-slot-audit-followup-d02f932f.md` — EXIT 0.

Cargo gates NOT run (deferred to finalization): `cargo test --locked -p honkbox-server --test e2e_model_discovery` and `cargo clippy --locked -p honkbox-server --test e2e_model_discovery -- -D warnings`.