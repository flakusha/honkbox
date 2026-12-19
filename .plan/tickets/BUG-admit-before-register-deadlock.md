# BUG: `admit_before_register` test binary hangs at default parallelism

Status: done
**Scope:** crates/server/tests/admit_before_register.rs + cfg(test) suites mutating `residency::global()`
Priority: P1
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: the previously hanging invocation `cargo test --locked -p honkbox-server --test admit_before_register -- --test-threads=16` finishes deterministically (no hang, no assertion failure) across repeated runs and at default/2 threads; the panic-safety guard releases a parked `Gate` on every exit path; every cfg(test) suite that reconfigures or leases `residency::global()` serializes on one shared lock.
Verification: cargo fmt --all -- --check; 5x `--test-threads=16`, default threads, `--test-threads=2` all exit 0 (474 passed, 1 ignored); idol bin tests 3x exit 0 (11 passed); clippy `-p honkbox-server --all-targets -- -D warnings` exit 0. Evidence .tmp/intercom/abr-final-*.log, abr-idol.log, abr-clippy5.log.
Links: .tmp/intercom/abr-bt.txt (lldb all-thread dump of the hang: `BlockingPool::shutdown` waiting on the parked `Gate::wait` spawn_blocking task); .tmp/intercom/LANE-abr-deadlock-2026-12-13.md; crates/server/tests/ledger.rs:4-7 (per-binary-process globals convention)

## Finding

Two stacked defects, both test-suite-only (no production bug):

1. Panic becomes a process-wide hang. `jobs_and_queue_readouts_agree_while_a_request_waits`
   parks request A in `ParkOnceLlm::complete` on a std condvar inside `spawn_blocking`. If the
   test body panics before `gate.open()`, the `#[tokio::test]` runtime drop blocks in
   `BlockingPool::shutdown` waiting for that parked task, which never returns — the whole test
   process wedges (>15 min observed) instead of reporting a failure. lldb stacks captured the
   exact three-thread shape.
2. Cross-test mutation of the process-wide ledger. `routes/idol/tests.rs` `widen_slots` /
   `zero_slots` call `residency::global().configure(...)` while sibling suites run in the same
   binary (each cargo test binary is one process). A reconfiguration landing between request A's
   acquire and request B's enqueue makes B's demand-bearing enqueue fail outright, so `queued`
   reads 0 and the invariant assertion fails — triggering (1). The `admission`
   `demand_admission_tests::never_fitting_demand_maps_to_503_before_any_lease` test is
   sensitive the same way (a widened sibling capacity makes its 2-slot demand FIT and acquire).

## Change

- `GateGuard` opens the gate on every exit path (panic-safe), so an early failure releases A and
  the runtime drains.
- `#[cfg(test)] pub(crate) static TEST_LEDGER_LOCK` in `crates/server/src/admission.rs`; lock
  order documented there: the admit binary takes `SLOT_LOCK` first, `TEST_LEDGER_LOCK` second;
  idol suites and the demand test take only the ledger lock.
- Idol `SlotsGuard` now holds the ledger lock for the whole test (configure + restore under one
  hold). A bounded (5 s) wait replaces the implicit "B already enqueued" race before the
  agreement assertions; no assertion weakened.

## Acceptance criteria

- [x] The t16/default/t2 invocations finish (no hang) with the invariant assertions intact.
- [x] A panic in the test body can no longer wedge the process (gate released via Drop).
- [x] Every same-process `residency::global()` reconfigurator (idol tests) and sensitive acquirer
      (demand test) serializes on the shared lock.

git issue: pending
