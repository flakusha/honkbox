# TASK: Single-flight component ordering and prepare gate

Status: proposed
Priority: P3
Epic: epic-external-tools
Owner: unassigned
Acceptance: a multi-file model download plan enqueues shared components first, skips already-installed and already-pending components, and a job that needs a still-downloading component fails before admission with one typed `deps_downloading` error naming the missing slugs; no partial tree is admitted and no new HTTP route appears.
Verification: `cargo test --locked -p honkbox-server --test downloads`, `cargo test --locked -p honkbox-server --test models`, `cargo test --locked -p honkbox-server --test admit_before_register`, `bun run codegen:check`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.4; `crates/server/src/downloads/{manager,fetch,resume}.rs`; `crates/server/src/routes/downloads.rs:36-108`; `crates/server/src/routes/jobs.rs`; `TASK-download-options-contract.md` (single-flight identity and plan/commit boundary; this ticket adds component ordering and the admission refusal)
Resources: per-test temp model roots, fake download state and local ledger; no live network, fixed port, GPU or shared cache

## Scope

Two honkbox-side pieces only:

- Component ordering: multi-file plans declare shared components, resolve them before the primary weight, join one in-flight component instead of queuing a duplicate, and commit only after every required component is present. `[UNKNOWN]` current component ordering in the download manager has not been re-read here.
- Prepare gate: job admission checks component readiness and returns the typed `deps_downloading` refusal with the missing slug list before a lease or job record is created. The existing download options contract retains ownership of single-flight identity, digest verification and atomic publish.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; no Amuse code, binary or managed ComfyUI process is introduced.

## Non-goals

No new HTTP route, provider adapter, new dependency, binary vendoring or change to `TASK-download-options-contract.md`'s plan/commit and token rules.

git issue: 737c192
