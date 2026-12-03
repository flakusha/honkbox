# TASK: Scheduler lifecycle spec

Status: done (2026-12-03; landed e2390e9)
Priority: P1
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: every 429/503 admission path constructs one AdmissionOutcome variant and one JobPhase transition
Verification: `cargo test --locked -p honkbox-server --test scheduler_lifecycle`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `crates/server/src/determinism.rs`, `crates/server/src/jobs.rs`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Add internal `AdmissionOutcome` enum (`AcquiredFast`, `AcquiredAfterQueue`, `RejectedOversized`, `RejectedNoWait`, `RejectedQueueFull`, `RejectedTimeout`, `CancelledQueued`) plus additive diagnostics DTO (`outcome`, `queue_wait_secs`, `retry_after_secs`, `queue_position`); wire mapping unchanged.
- Add internal `JobPhase` enum (`Queued`, `Admitted`, `Running`, `CancelRequested`, `Finished`, `Cancelled`, `Rejected`) mapped onto existing job event names; `GET /v1/jobs` entries gain additive `phase` derived from the cancellation token at snapshot time.
- Keep `Cancelled` terminal only when early stop is actually observed; otherwise surface `Finished` with a `cancelled_token` flag (decided: `JobInfo.cancelled_token`).

## Acceptance criteria

- [x] Every 429/503 path constructs one `AdmissionOutcome` variant.
- [x] Each variant maps to its status code plus reason string in a unit test.
- [x] Non-interruptible cancel-then-complete surfaces `Finished` with `cancelled_token=true`, never `Cancelled`.
- [x] Wire stays additive: no existing response field renamed or removed.

Neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.


git issue: bea3dae

## Outcome

Already satisfied before this lane picked the ticket up (2026-12-03): the S1
lane landed the enums, the additive wire fields and the contract test in
`e2390e9` (`.tmp/intercom/WHO-DOES-WHAT.md` rows 90/102), but the ticket file
was never updated. This lane changed no product code for this ticket; it
recorded the evidence and closed the `[UNKNOWN]` flag name.

- Every ledger admission result is constructed as one `AdmissionOutcome`
  variant in `crates/server/src/admission.rs` (`acquire_inner`:
  `AcquiredFast`, `RejectedOversized` x2, `RejectedNoWait`,
  `RejectedQueueFull`, `AcquiredAfterQueue`, `RejectedTimeout` x2,
  `CancelledQueued`); `acquired` / `busy_rejection` / `hard_rejection` assert
  the paired `JobPhase` transition (`Admitted` / `Rejected`).
- `crates/server/tests/scheduler_lifecycle.rs`
  (`admission_outcomes_map_to_status_code_and_reason`) pins status + reason +
  phase for all seven variants; `crates/server/src/admission/tests.rs` pins
  the 429/503 status codes.
- `JobPhase::terminal(early_stop_observed)`,
  `snapshot_phase_comes_from_the_cancel_token`,
  `non_interruptible_cancel_then_complete_is_finished_with_cancelled_token`:
  `Finished` with `cancelled_token=true`; `Cancelled` only on an observed
  early stop.
- Wire additive: `JobInfo.phase: Option<String>` and
  `JobInfo.cancelled_token: Option<bool>` (`crates/api-types`), filled by
  `crates/server/src/jobs_registry/ops.rs` from the token at snapshot time;
  `job_info_additive_fields_are_wire_compatible` pins absent-when-`None` and
  no renamed field.
- Flag name decided: `cancelled_token`.

Not delivered from the Change sketch (not an acceptance criterion): the
`outcome` and `queue_position` diagnostics fields. The 429/503 wire stays the
plain-text status + message contract; `queue_wait_secs` and
`retry_after_secs` are published under `queue.*` in `GET /v1/capabilities`.

Not re-run in this lane (operator order: no cargo commands). Evidence instead:
the lifecycle code and `scheduler_lifecycle.rs` are unchanged since `e2390e9`
(`git diff 92b3296 HEAD` touches only unrelated regions of `jobs.rs`), an
ancestor of master `92b3296`, whose full `bun run ci` (which runs
`cargo test --workspace --locked`) exited 0 (giwt run record
`20261203T104102-ci`).
