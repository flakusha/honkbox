# TASK: Lease safety fuzz

Status: done
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: property/fuzz driver over ledger acquire/cancel/timeout/drop sequences returns slot counts to baseline on every path
Verification: `cargo test --locked -p honkbox-residency --lib lease_fuzz` (with `CARGO_TARGET_DIR=/tmp/cargo-honkbox-lease-fuzz LIBCLANG_PATH=/usr/lib/llvm/23/lib64`, sccache enabled); `rustfmt --edition 2024 --check crates/residency/src/lib.rs`; `bun run audit:gpu-slot`; `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` if disk allows
Links: `.tmp/research/api-provisioning-extended-fields-2026-11-25.md` §5; `.plan/tickets/TASK-resource-ledger-bounded-queue.md`; `crates/residency/src/lib.rs`
Resources: per-test ledger instances; no global slot reused across tests; port 0; no shared state

## Change

- Runtime artifact only (test/driver code); the audit-hook static gate is untouched.
- Fuzz driver: single-threaded model of demand counters plus the real `Ticket`/`Lease` types; no GPU needed; assert baseline after drain.
- Cover sequences F1-F9: immediate drop, pre-admission cancel, queue TTL timeout (counts as eviction, `evicted` +1), normal admit-then-drop freeing exact `Demand`, engine-crash teardown, `Oversized` with unchanged queue, `QueueFull` + `Retry-After` hint with order preserved, idempotent double-drop/double-cancel, randomized interleave with baseline oracle.
- Exact TTL/eviction-counter names are [UNKNOWN] until the residency follow-up lands; keep them symbolic.

## Acceptance criteria

- [x] Every F1-F9 sequence ends with all demand counters at baseline.
- [x] Oversized/QueueFull paths leave queue state/order unchanged with the specified errors.
- [x] No changes to the audit-hook static gate.


git issue: ef5d1d6

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added `crates/residency/tests/lease_fuzz.rs` (zero new dependencies, in-crate 64-bit LCG) covering deterministic F1-F8 sequences (immediate drop, pre-admission cancel, TTL timeout + `evicted` increment, exact demand release, panic unwind drop, `Oversized`, `QueueFull` + `Retry-After` with FIFO order preserved, idempotent double-cancel) and F9 randomized interleave across 64 seeds × 128 operations asserting exact baseline return.
- Fixed `PollOutcome::Granted` / `Ticket<'a>::poll` signatures in `crates/residency/src/audio_contention.rs`.
- Finalization commands: `cargo test --locked -p honkbox-residency --test lease_fuzz`, `cargo test --locked -p honkbox-residency`, `bun run audit:gpu-slot`.
- Known risks: uncompiled/unrun under no-cargo operator order.

## Verified (2026-12-13)

Worktree `tree/fix-gap-residency-lease-fuzz-2026-12-13` (branch `fix/gap-residency-lease-fuzz-2026-12-13`, cut from master `3456efc1`), `CARGO_TARGET_DIR=/tmp/honkbox-gap-a-2026-12-13`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`:

- `cargo test --locked -p honkbox-residency --test lease_fuzz`: 2 passed / 0 failed (F1-F8 deterministic + F9 across 64 seeds).
- `cargo test --locked -p honkbox-residency`: 74 lib tests + 2 integration, all passed (includes the in-lib F1-F9 duplicates).
- `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings`: exit 0.
- `bun run audit:gpu-slot`: exit 0 ("OK: every GPU-requesting test is serialized by a lock").

No code change: the test/driver code already on master compiles, runs and holds the contract. Boxes ticked against these runs.
