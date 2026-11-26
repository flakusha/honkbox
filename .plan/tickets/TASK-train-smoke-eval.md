# TASK: Train smoke-eval stage

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** llm, training, eval, gate
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add the T7 stage: after merge/convert, load the merged GGUF through the
in-process `llm-worker` and run a fixed prompt set with the model's tool
template before the job commits `done`. A broken export fails the job.

**Context:** A merged GGUF that no longer parses is the silent failure mode; the gate must fail the job before registration.
**Acceptance Criteria:**

- Fixed prompt set (tool call, no-call/clarify, JSON-constrained) runs in the
  job's child or a bounded in-process call; no network.
- Grammar/schema output parses; a malformed or truncated export fails the job
  with a named stage error and no `done` record.
- Stage is skippable by request flag but recorded in the manifest either way.
- Runtime is bounded so a slow model cannot hold the lease indefinitely.

**Links:** `.tmp/research/llm-training-support-2026-11-30.md` §8 (T7),
`crates/llm-worker/src/lib.rs`.


git issue: 78fea6b
