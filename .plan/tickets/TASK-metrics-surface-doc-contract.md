# TASK: Document the /metrics surface contract and vocabulary

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `docs/guide/configuration.md` gains a `/metrics` section that inventories the served families across all three exporters, states that `kind` is four disjoint namespaces (17 model / 10 ledger / 12 job / 4 download) that must not be joined, records the drift rules when a route, kind or status code is added, states `committed` ledger values are estimates and not device measurements, and states there is no vLLM family-name compatibility. The stale "7 kinds" and "closed 9-kind vocabulary" comments in `crates/server/src/metrics.rs:10-11,28-29` are corrected to 17 model kinds and 10 ledger kinds. No family name, label, type, value, route or wire change.
Verification: `bun run check`, `cargo fmt --all -- --check`, `giwt plan check-links`
Links: `docs/guide/configuration.md:175-196`; `crates/server/src/metrics.rs:1-32,42-125,506-513`; `crates/server/src/routes/health.rs:103-109`; `crates/server/src/downloads/metrics.rs:7-25`; `crates/residency/src/lib.rs:56-115,1314-1399`; `TASK-operability-surfaces.md`, `TASK-llm-per-phase-timings.md`, `TASK-capability-honesty-gate.md` (dedupe)
Sources: `.tmp/research/metrics-vocabulary-cardinality-contract-2026-12-05.md` §§2-5,7-10
Resources: docs and comments only; no metric or DTO change.

## Scope

- Inventory the served families in the existing config guide near the resource-ledger readout (`:175-196`): the three exporters are concatenated at `routes/health.rs:117-119`, so a section covering only `metrics.rs` would miss the download and ledger families.
- State the four `kind` namespaces and their closed sets (`metrics.rs:120-143`, `residency/src/lib.rs:56-115`, `jobs_registry/state.rs`, `downloads/metrics.rs:7-25`): `embedding` (model) and `embed` (ledger) never match, and `ocr` has different closed sets, so cross-family joins on `kind=` mix namespaces.
- Record drift rules: a new route must enter `ROUTES` and, if dynamic, a `route_label` template or its traffic lands in `other` (`metrics.rs:42-88,400-453`); a new `ModelKind` or `DownloadKind` needs a `kind_slot` arm; a new `JobKind` is only a string filter (`metrics.rs:506-513`) and can go uncounted; an unlisted status code collapses to `other`.
- State the measurement caveat: `reason="committed"` is the sum of admission-time estimates held by live leases, not a device measurement; a `0` series is not a capability signal — compare `features.*` and `queue.kinds[].reserved` instead.
- State that "vLLM-vocabulary subset" means Prometheus text exposition and naming conventions only, with no vLLM family-name compatibility or converter.
- Correct only the two stale count comments in `metrics.rs:10-11,28-29` to 17 model kinds and 10 ledger kinds; keep all other comments and all behavior unchanged.

## Non-goals

No new metric or label, no `kind` rename (breaking dashboard churn), no capability-derived zero suppression, no family deletion, no golden test (separate ticket), no user-data label or cardinality budget change, no stability sign-off or policy decision, and no new API surface.
