# TASK: Typed external job state transitions

Status: proposed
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
