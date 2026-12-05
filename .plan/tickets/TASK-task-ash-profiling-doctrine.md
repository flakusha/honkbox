<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-ash-profiling-doctrine

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Adopt the Ash kernel profiling doctrine so ponytail profile-first comments cite producible data. Research: `.tmp/research/ash-profiling-doctrine-2026-12-04.md` (proposed, not implemented).

Grounded state: wall-clock per-phase timings exist (prefill/decode/sampler/projector + drafted/accepted in `crates/llm-worker/src/backend.rs:479-511`, Ash mirror `crates/ash-backend/src/llm.rs:102-265`); Bun bench harness `scripts/llm-bench/` (bench.ts interleave, ceiling.ts roofline math, kld.ts gate) exists. Missing (zero-hit grep): no nsys/nvprof, no Vulkan timestamp queries, no Tracy/puffin, no per-kernel attribution anywhere in crates/ — every `ponytail: ...if profiling shows...` comment (compute.rs:395, moss_gpu.rs:42, dit/flow.rs:3) cites data that cannot be produced; no roofline methodology doc.

Doctrine: (1) measure in three paired layers — wall-clock phases (have), Vulkan timestamp queries around dispatch batches (new hooks in ash-backend/src/device.rs + compute.rs, query-pool ring, host readback only when armed), nsys traces for ground truth; never trust wall-clock alone. (2) One timestamp pair per dispatch-batch boundary (prefill chunk, decode step, VAE/UNet block), not per shader; runtime/env-flag gated, zero cost when off. (3) Roofline interpretation against ceiling.ts bytes/FLOP model: below memory roofline + high occupancy = dispatch/copy overhead (fuse/batch); on roofline = accept or quantize; below both = host-side stall (confirm with nsys before touching shaders). (4) Promotion rule: profile-first comment converts to kernel change only with paired before/after report (phase + timestamp + nsys) beside the ticket; noise bound from bench.ts interleave. Open: timestamp support on lavalife/lavapipe CI (likely absent — gate profiling runs to real GPUs, CI stays wall-clock); whether llama_perf_context feeds the same report.

Priority: P2
Effort: Medium
Caveats: TOCTOU: query-pool ring readback only when armed, no concurrent consumer; security: n/a (dev-time instrumentation); authorization: env-flag gated; parallelism: per-batch not per-shader to avoid perturbing measurement; lock/unlock lifecycle: query pool reset per armed run; partial failure: CI without timestamp support falls back to wall-clock; rollback: hooks compile to no-ops when flag off; stale state: no cached timings across runs; data races: host readback after batch fence only; idempotency: n/a; observability: this ticket IS observability — reports committed beside tickets.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
