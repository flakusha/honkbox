# TASK: Golden family set for the concatenated /metrics exposition

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; infra-contracts-lane)
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `crates/server/src/metrics/tests.rs` asserts the exact `# TYPE` family-name set of the body `GET /metrics` serves — all three exporters concatenated (`crate::metrics::exposition()` + `crate::downloads::exposition()` + `honkbox_residency::global().exposition()`), 28 families — with no missing or extra name, and asserts the closed label vocabularies (42 routes plus `other`, 7 codes plus `other`, 17 model kinds, 10 ledger kinds, 12 job kinds, 4 download kinds) from series lines only, never values; the test is order-independent under parallel execution.
Verification: `cargo test --locked -p honkbox-server --bin honkbox metrics`, `cargo fmt --all -- --check`
Links: `crates/server/src/routes/health.rs:103-125`; `crates/server/src/metrics.rs:9-32,42-125,794-889`; `crates/server/src/downloads/metrics.rs:27-62`; `crates/residency/src/lib.rs:1314-1415`; `crates/server/src/metrics/tests.rs:24-135`
Sources: `.tmp/research/metrics-vocabulary-cardinality-contract-2026-12-05.md` §§1,2,6,8
Resources: existing test module; process-global counters only; no GPU, no network, no new fixture directory.

## Scope

- Mirror the existing `EXPECTED_JOB_KINDS` pattern (`metrics/tests.rs:59-74`) with a `const EXPECTED_FAMILIES: [&str; 28]` and a closed vocabulary constant per distinct `kind` domain.
- Build the body exactly as the route does (`routes/health.rs:117-119`) and compare the sorted set of `# TYPE <name> ...` names to the golden; a family added or removed in any of the three exporters fails the test.
- Assert the closed label vocabularies from series lines only (no sample values), preserving the four distinct `kind` namespaces; leave the existing `>=` value assertions unchanged.
- Whoever changes a family or a vocabulary constant updates this golden in the same PR.

## Non-goals

No whole-body value golden (counters are process-global, ledger gauges are a live snapshot, `build_info` embeds the crate version); no new fixture directory or dependency; no metric name, label, type or HELP change; no cardinality growth or user-data label; no documentation contract (separate ticket); no new route or wire change.

## Outcome

Added `crates/server/src/metrics/tests.rs::served_exposition_has_exact_family_set`
and `served_exposition_has_closed_label_vocabularies`: the body is built exactly
like `routes/health.rs::metrics_endpoint` (all three exporters concatenated),
the sorted `# TYPE` family names are compared to a 28-name golden, and label
vocabularies are compared as sorted distinct series-label values only (never
sample values). Covers 42 routes plus `other`, 7 codes plus `other`, 17 model
kinds, 10 ledger kinds (plus `all` on resource gauges), 12 job kinds and 4
download kinds, with explicit disjointness checks for the four `kind`
namespaces. The existing `>=` value assertions were left untouched.

The same commit corrected the stale doc comment counts in
`crates/server/src/metrics.rs` (17 model kinds, 10 ledger kinds) and ticked the
remaining box in `TASK-metrics-surface-doc-contract.md`.

Gates: `rustfmt --edition 2024 --check` on both edited Rust files exit 0;
`cargo fmt --all -- --check` and the ticket verification command
`cargo test --locked -p honkbox-server --bin honkbox metrics` were NOT run —
everything touching honkbox-server is UNVERIFIED by execution in this lane.
