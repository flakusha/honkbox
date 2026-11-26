# TASK: Train route contract tests

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** llm, training, tests, route
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Mirror the Fizgig route matrix (`crates/server/tests/fizgig.rs`) for
`/v1/train`, using a fake trainer script so the suite needs no GPU, no network
and no real venv.

**Context:** The route is a copy-adapt of Fizgig; its test matrix is the contract that keeps the copy honest.
**Acceptance Criteria:**

- 501 when disabled or unprobed; no job record and no child process.
- 400 matrix: traversal, symlink escape, non-allowlisted trainer, oversize
  dataset, bad hyperparameters; each refusal spawns nothing.
- Happy path: `202` -> `queued` -> `running` -> `done`, `result.json` parsed,
  manifest written, bundle fetchable, lease released.
- Cancel: soft sentinel honored; ignored sentinel hard-kills the group;
  terminal state is `cancelled` exactly once.
- Cap/GC: over-cap artifact fails the job with a named error; terminal records
  are pruned to the cap.
- Restart mid-job leaves no half-committed bundle (`.part` rename rule).

**Test contract:** `.tmp/research/llm-training-support-2026-11-30.md` §7.

**Links:** `crates/server/tests/fizgig.rs`,
`crates/server/src/routes/python_sidecar.rs`.


git issue: 51d5bce
