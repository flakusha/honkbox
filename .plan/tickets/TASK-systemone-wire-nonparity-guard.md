# TASK: Pin the `/v1/systemone` wire non-parity guard

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: a doc note states that `/v1/systemone` is not a drop-in for the loop-lore decision client (no `model` in `SystemOneResponse`, `deny_unknown_fields` on the request, choice `criteria` is `String`-only, `score` answer is a string level plus confidence, `noul` answer is `abstain: bool`, non-stub deployments return a named 501), and a serde fixture test in the existing `dto_tests` module asserts the serialized response keys are exactly `answers` and `usage`, that an unknown request field fails deserialization, and that the typed answer shapes stay string/bool. The fixture fails if a `model` key appears in the response or `deny_unknown_fields` is removed. No generated TS diff (DTO unchanged), no route or code behavior change.
Verification: `cargo test --locked -p honkbox-api-types systemone`, `bun run docs:check`, `bun run plan:index:validate`, `bun run plan:index:check`
Links: `crates/api-types/src/api/systemone.rs:118-125,127+`; `.tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:40-52`; `FEAT-decision-systemone-endpoint.md:25,27` (stub-route feature, dedupe)
Sources: `.tmp/research/next-items-refresh-2026-12-08.md:26,48-58`
Resources: one api-types unit test; no model, GPU, port, DB, or network.

## Scope

- Add a doc note that `/v1/systemone` is not a drop-in for the loop-lore decision client: no `model` in `SystemOneResponse`, `deny_unknown_fields` on the request, choice `criteria` is `String`-only, `score` answer is a string level + confidence, `noul` answer is `abstain: bool`, and non-stub deployments return named 501 **[D]**.
- Add a small serde fixture test in the existing `dto_tests` module (`crates/api-types/src/api/systemone.rs:127+`) asserting the serialized response keys are exactly `answers` and `usage`, that an unknown request field fails deserialization, and that the typed answer shapes stay string/bool.
- Do not add `model` to the response and do not edit consumer code; that is the separate wire decision.

## Acceptance criteria

- `cargo test --locked -p honkbox-api-types systemone` passes with the new fixture; `bun run docs:check` exits 0.
- The fixture fails if a `model` key appears in the response or `deny_unknown_fields` is removed.
- No generated TS diff (DTO unchanged), no route/code behavior change.

## Dedupe

`FEAT-decision-systemone-endpoint.md` owns the stub feature; the consumer contract lives in loop-lore; this guard only pins the current wire truth.

git issue: e36c58b
