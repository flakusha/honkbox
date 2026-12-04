# TASK: Device-aware GPU slots

Status: in-progress
Priority: P2
Epic: epic-external-tools
Owner: surfaces-lane
Acceptance: ledger slots carry a device id, demand can express affinity, and
admission never assigns two mutually exclusive jobs to the same device; a
single-device request reports which GPU was picked.
Verification: `bun run audit:gpu-slot`, `cargo test --locked -p
honkbox-residency`, `bun run test:server`, `bun run codegen:check` if DTOs move.
Links: `.tmp/research/multi-gpu-2026-11-20.md` §4.2,
`TASK-device-capacity-gates.md`, `TASK-device-selection-rank-review.md`.
Resources: no real second GPU in CI; tests use injected device inventory.

## Change

- Extend the fixed kind ledger with device id + affinity, keep the single-slot
  default unchanged when no affinity is requested.
- Report the chosen device in the existing job status/capability surface.

## Non-goals

Cross-device batch sharding, `CUDA_VISIBLE_DEVICES` process layouts, a second
scheduler (all in the follow-up recipe ticket).

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added zero-dependency device-axis types in `crates/residency/src/device.rs` (`DeviceId`, `DeviceAffinity::{Any, Only, Prefer}`, `DeviceDemand`, `DeviceSlot`, `DeviceSlotSnapshot`) and wired them into `crates/residency/src/lib.rs` (`Demand::with_affinity`, `Ledger::with_devices`, `Ledger::configure_devices`, `Ledger::devices`, `Ledger::try_acquire_on`, `Ledger::enqueue_on`, `Lease::device_id`, `Lease::device_name`, `LedgerAdmission::devices`). Default single-slot behavior (`gpu:0`) is unchanged when no affinity is requested; per-device slot and exclusivity tracking ensures two mutually exclusive jobs are never assigned to the same device.
- Surfaced the chosen device on existing status/capability DTOs: additive `JobInfo::device` (`crates/api-types/src/api/jobs.rs`), additive `QueueCapabilities::devices` (`crates/api-types/src/api/capabilities.rs`), wired via `GpuLease::device_name` (`crates/server/src/admission.rs`), `Registry::register_on_device` (`crates/server/src/jobs_registry/{state,ops}.rs`), `admit_then_register` (`crates/server/src/routes/chat_prep.rs`), and `routes/capabilities.rs`.
- Added multi-GPU injected-inventory unit tests in `crates/residency/src/device_tests.rs` and updated `crates/server/tests/scheduler_lifecycle.rs` with `JobInfo::device` wire compatibility and GPU-vs-CPU snapshot coverage.
- Finalization commands owed: `bun run audit:gpu-slot`, `cargo test --locked -p honkbox-residency`, `bun run test:server`, `bun run codegen:check` (note: `packages/web-ui/src/gen/` regeneration owed at finalization).
- Known risks: code and tests were formatted with `rustfmt --edition 2024` only and are UNRUN.