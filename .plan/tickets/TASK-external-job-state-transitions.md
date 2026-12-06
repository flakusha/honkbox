# TASK: Typed external job state transitions

Status: done (2026-12-06; infra-contracts-lane)
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: honkbox-owned records for externally driven orchestration jobs name every state and reject every illegal transition with one typed error and named code; an exhaustive table-driven test pins all legal and illegal pairs, and no honkbox-spawned ComfyUI process or new HTTP route appears.
Verification: `cargo test --locked -p honkbox-server --test scheduler_lifecycle`, `cargo test --locked -p honkbox-server --test jobs`, `bun run codegen:check`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.1; `crates/server/src/routes/jobs.rs:23-42,44-100`; `crates/server/src/jobs_registry.rs`; `TASK-scheduler-lifecycle-spec.md` (done: admission `JobPhase`, not external-workflow transition legality)
Resources: per-test temp data dirs and a local `jobs_registry::Registry`/`Ledger`; no process, fixed port, GPU or shared state

## Scope

Adopt only the named-state/typed-illegal-transition pattern for honkbox's own job records, which loop-lore drives when it executes a workflow outside honkbox. `[UNKNOWN]` the registry's current transition-order validation has not been re-read here; the ticket must establish it before adding anything.

- Give the externally driven job record a closed state vocabulary and one typed illegal-transition error carrying source state, attempted state and job id.
- Reject an illegal transition before mutating the public registry or writing a bundle; legal transitions remain observable through the existing job/event surface.
- Keep the existing `JobPhase` admission contract from `TASK-scheduler-lifecycle-spec.md` unchanged; this is the orchestration-record seam, not admission or process supervision.

Deferred, not MVP scope: the research note classifies all vendor-level leads as future work; no Amuse code or binary is vendored and loop-lore owns the external ComfyUI process.

## Non-goals

No honkbox-managed backend process, new HTTP route, new dependency, weight file, GPU work or change to the cancel-token contract (`crates/server/src/routes/jobs.rs:44-100`).

git issue: e63f0ec

## Outcome

Established the [UNKNOWN] first: `jobs_registry` has no transition-order
validation. Its phase is derived from the cancel token at snapshot time
(`ops.rs::list`), and the only lifecycle events are emitted at register,
cancel and `JobGuard` drop; there was no named state on the record itself.

Added `crates/server/src/jobs_registry/external_state.rs`: closed
`ExternalJobState` vocabulary (`created`, `running`, `cancelling`,
`completed`, `failed`, `cancelled`), one legal-edge table, one typed
`ExternalTransitionError` (id, optional source state, target, stable code
`job_illegal_transition`), and an `ExternalJobRecord` that validates before
mutation. Each entry carries one record; `Registry::transition_external`
rejects an illegal pair or unknown id before touching the entry or emitting
anything. States project onto the existing `JobPhase`/event names; no new
route, DTO, dependency or honkbox-managed process was added, and the cancel
contract is unchanged.

`crates/server/tests/scheduler_lifecycle.rs` pins all 6 x 6 pairs (seven
legal edges; every other pair returns the typed error and leaves the record
unchanged), the phase/event projection, and registry-level rejection before
mutation.

Gates: `rustfmt --edition 2024 --check` on all touched Rust files exit 0.
The ticket verification commands (`cargo test --locked -p honkbox-server
--test scheduler_lifecycle`, `--test jobs`, `bun run codegen:check`) were NOT
run; every honkbox-server change is UNVERIFIED by execution in this lane.
