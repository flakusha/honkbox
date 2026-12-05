# TASK: Document observed outbound timeout and cancellation limits

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-docs-tooling
Owner: unassigned
Acceptance: `docs/guide/outbound-timeouts.md`, linked from `docs/guide/configuration.md` or `docs/guide/operations.md`, records only the limits the current code exhibits: ComfyUI job client has no whole-request bound (`routes/apps.rs:369-373`); download metadata is 30 s while body transfer is deliberately unbounded (`downloads/state.rs:29-31`); mesh has connect 10 s / read 300 s, no whole-request or idle bound, and pooling disabled (`mesh/proxy.rs:32-41`); a download POST task is detached from client disconnect (`downloads/manager.rs:288-290`); `JobGuard::drop` unregisters without marking cancellation (`jobs_registry/guard.rs:37-55`); ComfyUI cancel notifications are best-effort with results discarded (`routes/apps/workflow_run.rs:156-167`). Each row names its code anchor and says "observed", not "guaranteed"; no new timeout number, retry class, SLO, or cancellation semantic is introduced.
Verification: `bun run docs:check`; `bunx markdownlint-cli2 docs/guide/outbound-timeouts.md`
Links: `crates/server/src/routes/apps.rs:354-382`; `crates/server/src/downloads/state.rs:22-39`; `crates/server/src/mesh/proxy.rs:26-47`; `crates/server/src/downloads/manager.rs:280-300`; `crates/server/src/jobs_registry/guard.rs:25-57`; `crates/server/src/routes/apps/workflow_run.rs:156-167`; `TASK-task-job-retry-resumability-contract.md` and `TASK-cancel-checkpoint-taxonomy.md` (job-level retry/cancel, not outbound-call limits)
Sources: `.tmp/research/outbound-timeout-retry-cancellation-2026-12-05.md` §§Reading notes, "Where policy is absent or implicit", §Cancellation semantics
Resources: docs only; no code, fixtures, network probes, or shared state.

## Scope

- Add one guide page with a compact table: path, observed bound (or explicit "none"), observed cancellation behaviour, and the code anchor. Use the five verified rows in Acceptance; keep the wording descriptive so an operator can tell an accident from a deliberate design choice.
- Link the page from the existing operator guide navigation using the same relative-link style as `docs/guide/configuration.md` / `docs/guide/operations.md` so `bun scripts/docs-links.ts` can resolve it.
- State explicitly that the page records today's behaviour and does not choose retry/backoff values, add a global timeout policy, or change any route.

## Non-goals

- No implementation of a ComfyUI job timeout, cancel notification bound, mesh whole-request deadline, idempotency key, or `Retry-After` handling.
- No duplicate of the job-level retry/resumability contract, the cancel checkpoint taxonomy, or the remote-vision fetch proposal; those remain their own tickets.
