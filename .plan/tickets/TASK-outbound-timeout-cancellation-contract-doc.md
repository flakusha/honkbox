# TASK: Document observed outbound timeout and cancellation limits

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-docs-tooling
Owner: docs-contracts-lane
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


## Outcome (docs-contracts-lane, 2026-12-06)

ALREADY SATISFIED on master — no new writing needed. Evidence:
`docs/guide/outbound-timeouts.md` exists on master (commit `7ef6848e` "docs:
record observed outbound timeout limits", present in this worktree at base)
with all six acceptance rows, each carrying a code anchor: ComfyUI job client
no whole-request bound (`routes/apps.rs:369-373`), download metadata 30 s with
unbounded body (`downloads/state.rs:29-31`), mesh connect 10 s / read 300 s,
no whole-request or idle bound, pooling disabled (`mesh/proxy.rs:32-41`),
detached download POST task (`downloads/manager.rs:288-290`), `JobGuard::drop`
unregister-without-cancellation (`jobs_registry/guard.rs:37-55`), and
best-effort ComfyUI cancel notifications with discarded results
(`routes/apps/workflow_run.rs:156-167`). Anchors re-verified against the code
in `tree/docs-contracts-2026-12-06`: client built without timeout
(`apps.rs:371-375`), `METADATA_TIMEOUT = Duration::from_secs(30)` with the
"body transfers are unbounded" comment (`downloads/state.rs:29-31`),
`connect_timeout`/`read_timeout` + `pool_max_idle_per_host(0)`
(`mesh/proxy.rs:32-41`), detached `tokio::spawn(run_download(...))`
(`manager.rs:288-290`), guard `Drop` publishing Finished without marking
cancellation (`guard.rs:37-55`), fire-and-forget `/queue` + `/interrupt`
POSTs (`workflow_run.rs:156-167`). The page states it records today's
behaviour and chooses no policy; `docs/guide/configuration.md` links it from
"Observed outbound limits" in the relative style docs-links.ts resolves. No
new commit for the doc itself; this ticket file is the only change here.

Gates:
- PASS `bunx markdownlint-cli2 --config .tmp/markdownlint-plan.json
  docs/guide/outbound-timeouts.md` — 0 issues (~0.3 s).
- PASS `bun run docs:check` — 15 files, links ok (~0.1 s).
- PASS `giwt plan check-links` — 525 markdown files, all internal links and
  comment citations resolve (~1 s).
- SKIPPED `bun run check` — contains cargo; lane cargo-free.

Risks: none; page wording stays descriptive (no policy chosen).
