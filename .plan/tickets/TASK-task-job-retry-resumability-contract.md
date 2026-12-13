<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-job-retry-resumability-contract

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Epic:** epic-full-ai-cycle
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Cross-cutting job retry/backoff + resumability contract for the scheduler/journal tickets to converge on. Research: `.tmp/research/job-retry-resumability-2026-12-04.md` (proposed). Only per-seam behavior exists today.

Grounded state: admission RETRY_AFTER_HINT_SECS=1 (`admission.rs:80`), single 429-header source, no retry loop; mesh parse_retry_after (`mesh.rs:467`, `proxy.rs:137-161`) maps hints, never relays; downloads ETag-resume + one cold retry (`downloads/fetch.rs:283-320`), no backoff; downloads seam files `crates/server/src/downloads/fetch.rs`, `crates/server/src/downloads/resume.rs`, `crates/server/src/downloads/state.rs`; Comfy seam single-shot (`workflow_run.rs:425-448`), recovery only via /history/{prompt_id} + /view; idempotency per-route ledgers (blender.rs:129-315, openscad.rs:130-268, commands.rs:55-94, image_ops_dedup.rs:1-43), no shared primitive; journal explicit resume with stage-hash revalidation, orphans marked interrupted never auto-restarted (`job_journal.rs:308-478`).

Contract: (1) classes — retryable = 429/503-admission, 502/503/504 upstream, network errors, cancel-safe pre-commit stages; fatal = 4xx validation, digest mismatch, license/weight absence, post-commit failure (resume not retry); cancel is terminal-by-intent. (2) Backoff — jittered exponential base 1s (matches hint), x2, cap 30s, max 3 synchronous retries; honor larger upstream/admission Retry-After; warn-log every attempt with attempt/reason/next-delay. (3) Idempotency keys — promote Blender/OpenSCAD shape to one shared primitive ((consumer,key)->job_id, same-key-same-request replays, different-request conflicts); optional Idempotency-Key on every mutating route, carried on the journal record. (4) Resume-from-checkpoint — extend journal stage-hash scheme to long stages (diffusion step ranges, prefill KV); resume revalidates plan + completed hashes, replays tail only; no uncommitted-output promotion, no blind resubmit on external-timeout. Open: Comfy history-poll retry bounds, shared-ledger lifetime/GC, max-attempt budget for multi-minute GPU stages.

Priority: P1
Effort: Medium
Caveats: TOCTOU: (consumer,key)->job_id mapping must be atomic; security: keys scoped per consumer, no cross-consumer replay; authorization: unchanged per-route auth; parallelism: bounded retries must not stampede admission (jitter + cap); lock/unlock lifecycle: ledger entries need GC bounds (open question); partial failure: pre-commit retry vs post-commit resume split is the core invariant; rollback: contract converges existing tickets, no flag-day; stale state: stage-hash revalidation before tail replay; data races: shared ledger needs the same mutex discipline as per-route ones; idempotency: this ticket IS the idempotency primitive; observability: warn-log every attempt with attempt/reason/next-delay.

## Downloads seam

The downloads transfer path owns the ETag-resume + one cold retry behaviour quoted in the grounded-state
line above (`crates/server/src/downloads/fetch.rs:283-320`, `crates/server/src/downloads/resume.rs:137-161`,
`crates/server/src/downloads/resume.rs:425-448`). It adopts this ticket's own policy — jittered exponential
base 1s, x2, cap 30s, max 3 synchronous retries — and introduces no second backoff policy. Its failure
classes are the ones named above: a `429` admission response is retryable, a digest mismatch and a full disk
are fatal, and a `404` is a permanent class rather than `network_transient`.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
- [ ] A downloads fixture whose transfer path answers `429` with `Retry-After: 1` is retried on the transfer path and then succeeds (one fixture).
- [ ] A `checksum_mismatch` outcome and a `disk_full` outcome are never retried (one fixture each).
- [ ] A `404` response maps to a permanent failure class, never `network_transient` (one fixture).
