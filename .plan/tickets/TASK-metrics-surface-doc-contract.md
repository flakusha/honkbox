# TASK: Document the /metrics surface contract and vocabulary

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P2
Epic: epic-full-ai-cycle
Owner: docs-contracts-lane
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


## Acceptance criteria

- [x] Stale count comments in `crates/server/src/metrics.rs` corrected to 17 model kinds and 10 ledger kinds (infra-contracts-lane, 2026-12-06, `feat/p3-infra-contracts-2`).
## Outcome (docs-contracts-lane, 2026-12-06)

Landed: `docs/guide/configuration.md` gains "The `/metrics` surface" section —
three-exporter inventory, the four `kind` namespaces with sizes (17 model /
10 ledger / 12 job / 4 download, all re-counted against the code in
`tree/docs-contracts-2026-12-06`), the no-join rule (`embedding` vs `embed`;
`ocr` in two namespaces), the drift rules (ROUTES/route_label→`other`,
`kind_slot` arms, `note_job_started` string filter), the committed-estimates
caveat with the `features.*` / `queue.kinds[].reserved` comparison, and the
no-vLLM-family-compatibility statement. Verified counts: model 17
(`metrics.rs:125-143`), ledger 10 (`residency/src/lib.rs:61-119`), job 12
(`metrics.rs:148-161`), download 4 (`downloads/metrics.rs:7-25`), exporters
concatenated (`routes/health.rs:116-119`).

NOT LANDED (lane constraint): the two stale comments in
`crates/server/src/metrics.rs:10-11,28-29` ("7 kinds", "closed 9-kind
vocabulary") are a Rust-file edit and this lane is DOC-ONLY / cargo-free by
operator order, so they are still stale on this branch. A code lane should
apply the one-line comment correction (17 model kinds, 10 ledger kinds) with
`cargo fmt`/clippy gates. Everything else in Scope landed.

Gates:
- PASS `bunx markdownlint-cli2 --config .tmp/markdownlint-plan.json
  docs/guide/configuration.md` — 0 issues (~0.4 s).
- PASS `bun run docs:check` — 15 files, links ok (~0.1 s).
- SKIPPED `bun run check`, `cargo fmt --all -- --check` — cargo-containing;
  lane is cargo-free (the fmt gate is only needed for the metrics.rs comment
  fix, which is deliberately not applied).

Risks: dashboard vocabulary unchanged; the metrics.rs comment fix is the
single open item (tracked here, Status in-progress).
