# FEAT: Linear block-command execution

Status: proposed
Priority: P0
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `POST /v1/commands` durably records a validated linear `image.generate → image.resize → image.edit` plan, runs it as one `Command` job through existing handlers/artifacts/events, and publishes a path-free manifest-last bundle; failed/cancelled/partial runs never publish success.
Verification: `cargo test --locked -p honkbox-server --test command_execution`; `cargo test --locked -p honkbox-server --test command_blocks`; `cargo test --locked -p honkbox-server --test job_content`; `bun run codegen:check`; `bun run check`
Links: `.tmp/research/workflow-command-orchestration-research-2026-11-26.md`; `.plan/tickets/FEAT-command-block-registry.md`; `.plan/tickets/TASK-command-validation-and-plan-preview.md`; `.plan/tickets/TASK-image-ops-command-dto.md`; `.plan/tickets/TASK-image-ops-manifest-last.md`; `.plan/tickets/TASK-blender-terminal-hardening.md`; `crates/server/src/routes/image_ops_exec.rs`; `crates/server/src/jobs.rs`
Resources: per-test data/job/artifact roots; stub `SdPipeline`; local `Registry` and `Ledger`; no GPU/model/external process/fixed port

## Context

- **[FACT]** `run_image_op_units` already exposes an internal image-op execution seam (`crates/server/src/routes/image_ops_exec.rs:471`).
- **[FACT]** `JobRegistry` owns live jobs, cancel tokens, progress/result events, and bounded replay; Fizgig has a separate private registry that this ticket must not copy.
- **[FACT]** Blender is the manifest-last and stage-boundary cancellation precedent.
- **[INFERENCE]** P0 proves end-to-end chaining before adding DAG scheduling or external-app blocks.

## Change

1. Add `JobKind::Command` with wire label `command`; wire it through job labels, metrics, OpenAPI, capabilities, job/event DTOs, and generated types.
2. Add `POST /v1/commands` with `Idempotency-Key` header. Scope dedupe by authenticated consumer plus canonical command hash. Same key/same command replays the accepted response; same key/different command is 409; no cross-consumer replay.
3. Accept only a validated linear chain over `image.generate/v1`, `image.resize/v1`, and `image.edit/v1`, or the equivalent `image.refine/v1` scenario. Branching returns a named unsupported-shape error until the DAG scheduler lands.
4. Persist the original command and resolved plan under a unique job directory before returning 202. This is the minimum durability boundary; full journal/resume remains later work.
5. Extract minimal internal execution functions from generation/edit handlers and reuse `run_image_op_units` for resize. Public route behavior must remain unchanged; internal stages do not call public HTTP routes or create nested jobs.
6. Acquire one coarse `ResourceKind::Sd` command lease before heavyweight generation/edit work; hold it through the linear chain. This deliberately leaves the GPU slot held during CPU resize and must be reported as the P0 scheduling ceiling. No load/process starts before the lease.
7. Execute stages in plan order. Each stage records origin step, block/version/digest, resolved input/output artifact ids, attempt, phase, demand/lease, backend/model identity, cache/rewrite status, timing, cancel/interruptibility, and named error.
8. Commit each stage output atomically before dependent execution. Reuse artifact registration and `jobs.rs` atomic helpers; stream large outputs where the existing artifact API supports it.
9. Write the final path-free `manifest.json` last with original command hash, plan hash, block/scenario digests, stage records, artifact hashes/sizes/roles, outcome, and warnings.
10. Emit existing job events with additive stage id/progress fields. SSE remains a liveness hint; terminal status and manifest are durable truth.
11. Cancel is one command-level target. Queued stages stop; running stages stop at their declared boundary. Do not claim mid-stage interruption where the handler only checks between units.
12. Register `image.refine/v1` only after its stub conformance fixture passes. Live-model smoke remains opt-in and pinned.

## Acceptance criteria

- [ ] A stub-backed three-stage command returns 202, one job id, one plan hash, and reaches a fetchable terminal record.
- [ ] The middle stage receives the committed upstream artifact id; no stage consumes a `.part`, host path, or uncommitted output.
- [ ] A failed middle stage prevents the dependent stage, releases the lease, preserves a terminal failure record, and publishes no success manifest/artifact event.
- [ ] Cancel before start, between stages, and during a cooperatively interruptible stage produces honest distinct outcomes and no orphan work.
- [ ] Duplicate submit executes once; changed command under the same key conflicts; another consumer cannot replay the first result.
- [ ] Manifest is written last; missing/invalid manifest yields `publication_incomplete` for content delivery, never implicit success.
- [ ] No 202 is returned before the accepted command and plan are durable.
- [ ] Public generation/edit/image-op route tests still pass after handler extraction.
- [ ] Capability and job-kind vocabularies include `command` consistently; no third job registry appears.

## Parallel/resource contract

Protocol tests construct local `Registry::default()` and `Ledger::new()` and pass them into execution. Each test owns a unique data/job/artifact root, command id, idempotency key, and stub pipeline. No global ledger, shared cache, fixed port, GPU, model download, or external process. Route/auth/OpenAPI tests that must use global hooks follow the existing serialized subgroup and restore all hooks. Failure/cancel tests use RAII cleanup and assert lease release on every return path.

## Non-goals

- Branching DAG scheduling, dynamic graphs, loops, cross-command edges.
- Per-stage custom demand, CPU resource kind, multi-GPU placement, preemption.
- Exact rewrite rules, best-effort quality changes, persistent KV reuse.
- Blender/OpenSCAD/ComfyUI blocks, raw graph proxy, arbitrary code.
- Automatic crash resume or exactly-once external side effects.



git issue: 99b738b
