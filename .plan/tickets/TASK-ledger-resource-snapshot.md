# TASK: All-kind committed ledger resource snapshot

Status: done
Priority: P0
Epic: epic-full-ai-cycle
Owner: honkbox-loop-good (lane feat/ledger-resource-snapshot)
Acceptance: one read-only ledger snapshot reports configured versus committed GPU slots, VRAM, RAM, and CPU threads in aggregate and per kind; `GET /v1/queue` exposes it additively and bounded Prometheus gauges track committed bytes without calling estimates measurements.
Verification: `cargo test --locked -p honkbox-residency resource_snapshot`; `cargo test --locked -p honkbox-server --test queue`; `cargo test --locked -p honkbox-server --test capabilities`; `bun run codegen:check`; `bun run check`
Links: `.tmp/research/workflow-command-orchestration-research-2026-11-26.md`; `.plan/tickets/TASK-resource-ledger-bounded-queue.md`; `.plan/tickets/TASK-queue-introspection.md`; `.plan/tickets/TASK-memory-readout-bytes.md`; `.plan/tickets/TASK-inference-cache-correctness.md`; `crates/residency/src/lib.rs`; `crates/server/src/routes/queue.rs`
Resources: test-local `Ledger`; no global singleton, GPU, model, external process, fixed port, or shared mutable fixture

## Context

- **[FACT]** `Demand` and `Capacities` already carry slots/VRAM/RAM/CPU; `Committed` exists internally (`crates/residency/src/lib.rs:126-235`).
- **[FACT]** `/v1/queue` currently exposes slot count and aggregate queue depth only (`crates/server/src/routes/queue.rs:32-64`).
- **[FACT]** `/v1/memory` reports swap-manager residents and estimated on-disk bytes, not all-kind ledger commitments (`crates/server/src/routes/runtime.rs:100-159`).
- **[FACT]** `TASK-memory-readout-bytes.md` owns per-resident LLM decomposition; `TASK-inference-cache-correctness.md` owns model demand/identity. This ticket owns neither.

## Change

1. Add `Ledger::resource_snapshot()` returning capacities, committed totals, and per-kind committed totals under one lock.
2. Add additive API DTOs:
   - `ResourceAmounts { gpu_slots, vram_bytes: Option<u64>, ram_bytes: Option<u64>, cpu_threads: Option<u64> }` for configured capacity; ledger `0` maps to `None` (unmanaged), never a fabricated zero budget.
   - `CommittedResources` with concrete `u64` totals; committed zero means no current commitment.
   - `LedgerResourceSnapshot { capacities, committed, per_kind[] }`; per-kind rows use the closed `ResourceKind` vocabulary and include queue depth/running count.
3. Add `QueueSnapshot.resources` without renaming/removing existing fields. Keep `/v1/memory` and `/running` semantics unchanged.
4. Add bounded Prometheus gauges for committed GPU slots, VRAM bytes, RAM bytes, and CPU threads, aggregate and per kind. Labels are kind/reason only; never job/user/model/prompt.
5. Document that committed values are sums of admission estimates, not device measurements. Actual VRAM/RSS measurement remains separate.
6. Regenerate OpenAPI/TypeScript and update capability/readout docs.

## Acceptance criteria

- [x] Snapshot is internally consistent: aggregate equals the sum of per-kind committed rows; capacity matches configured ledger values.
- [x] Acquire/release, cancel, timeout, and drop paths update committed values exactly; no leaked demand.
- [x] Unmanaged byte/thread dimensions serialize as `null`; committed zero remains `0`; tests pin the distinction.
- [x] Two reads without intervening work return equal snapshots; reading acquires no lease and changes no order/state.
- [x] Queue/capability/OpenAPI fields remain additive and generated bindings are current.
- [x] Metrics expose committed versus configured pressure with bounded labels and no user data.
- [x] No field claims measured VRAM/RAM; estimate wording remains explicit.

## Parallel/resource contract

Every test constructs its own `Ledger` with unique capacities/demands. No `global()`, shared static ledger, GPU, model, fixed port, or external process. Tests assert snapshot arithmetic and exact release after each outcome, not timing or test order.

## Non-goals

- Per-resident weights/KV/scratch decomposition (`TASK-memory-readout-bytes.md`).
- Model identity, estimator implementation, cache correctness (`TASK-inference-cache-correctness.md`, `TASK-memory-demand-estimator.md`).
- Scheduler policy, reordering, reservation, new routes, actual device measurement.
- Multi-GPU topology, preemption, per-user telemetry, alerting.



git issue: 20dd857
