# TASK: Golden family set for the concatenated /metrics exposition

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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
