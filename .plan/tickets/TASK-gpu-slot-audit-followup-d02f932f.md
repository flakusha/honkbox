# TASK: GPU-slot audit follow-up for commit d02f932f

Status: proposed
Priority: P2
Epic: none
Owner: unassigned
Acceptance: the changes of commit `d02f932f` (branch `fix/check-reds-2026-12-19`) are either landed on master or explicitly superseded, with `bun run audit:gpu-slot` exit 0 and the `rust-text`/`audit-gpu-slot` bun tests green; the `e2e_model_discovery` cargo gates are rerun once the pre-existing download-profile compile drift is resolved.
Verification: `bun run audit:gpu-slot`; `bun test scripts/lib/rust-text.test.ts scripts/audit-gpu-slot.test.ts`; `cargo test --locked -p honkbox-server --test e2e_model_discovery`; `cargo clippy --locked -p honkbox-server --test e2e_model_discovery -- -D warnings`.
Links: `.tmp/intercom/FIXED-check-reds-gpu-slot-2026-12-19.md:33`; `scripts/audit-gpu-slot.ts`; `scripts/lib/rust-text.ts:6-9`; `scripts/lib/rust-text.test.ts:62-70`; `crates/server/tests/e2e_model_discovery.rs:99-106,219-222`; commit `d02f932f` on `fix/check-reds-2026-12-19`; `.plan/tickets/TASK-gpu-slot-audit-hook.md` (done, does not own this follow-up).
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

- [ ] `bun run audit:gpu-slot` exits 0 on master.
- [ ] `bun test scripts/lib/rust-text.test.ts scripts/audit-gpu-slot.test.ts` passes, including the line-continuation regression test.
- [ ] `cargo test --locked -p honkbox-server --test e2e_model_discovery` compiles and passes after the download-profile drift is resolved.
- [ ] `d02f932f`'s changes are on master or explicitly superseded.