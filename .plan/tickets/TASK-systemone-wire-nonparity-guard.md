# TASK: Pin the `/v1/systemone` wire non-parity guard

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-09)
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

## Outcome

2026-12-08 (lane `feat/consumer-contracts-2026-12-08`): doc note landed in
`docs/guide/consumer-contracts.md` (§ `/v1/systemone` is not a drop-in
decision endpoint) naming all six mismatches: no `model` in
`SystemOneResponse` (top-level keys exactly `answers`/`usage`,
`[V] systemone.rs:118-125`), `deny_unknown_fields` on the request
(`[V] systemone.rs:64-76`), choice `criteria` String-only
(`[V] systemone.rs:45-48`), `score` answer string level + confidence
(`[V] systemone.rs:86-92`), `noul` answer `abstain: bool`
(`[V] systemone.rs:98-103`), and the named 501 on non-stub deployments.
Serde fixture added in the existing `mod dto_tests`
(`crates/api-types/src/api/systemone.rs`):
`response_keys_are_exactly_answers_and_usage` (fails if a `model` key
appears), `unknown_request_field_fails_deserialization` (proves
`deny_unknown_fields`), `score_and_noul_answer_shapes_stay_string_and_bool`,
`choice_criteria_is_string_only`. ZERO DTO/serde-attribute change, no
generated TS diff, no route change.
Status stays `in-progress` because `cargo test --locked -p honkbox-api-types
systemone` is owed (busy-box constraint: zero cargo in this lane).
Gates run: `rustfmt --edition 2024 --check` EXIT 0,
`bun run docs:check` EXIT 0, `bun run plan:index:validate` EXIT 0.

git issue: e36c58b

## Verification (2026-12-09)

Ran in this worktree (`tree/feat-consumer-contracts-2026-12-08`, shared target dir
`/tmp/cargo-honkbox` after `cargo clean -p honkbox-api-types -p honkbox-server`):
`cargo test --locked -p honkbox-api-types systemone` EXIT 0 — 8 passed / 0 failed,
all four lane fixtures among them (`response_keys_are_exactly_answers_and_usage`,
`unknown_request_field_fails_deserialization`,
`score_and_noul_answer_shapes_stay_string_and_bool`, `choice_criteria_is_string_only`).
Whole crate `cargo test --locked -p honkbox-api-types` EXIT 0 — 52 passed / 0 failed.
`cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` EXIT 0.
`cargo fmt --all -- --check` EXIT 0. Negative control: removing
`deny_unknown_fields` and adding `pub model: Option<String>` to `SystemOneResponse`
made `response_keys_are_exactly_answers_and_usage`,
`unknown_request_field_fails_deserialization` and `unknown_fields_are_rejected` FAIL
(exit 101, 5 passed / 3 failed); restored byte-for-byte (blake2 match) and the
suite passed again (8/0). Non-cargo: `bun run codegen:check` EXIT 0 ("openapi
covers all 87 mounted routes"), `docs:api:check` EXIT 0, `docs:check` EXIT 0,
`typecheck` EXIT 0, `plan:index` / `plan:index:check` / `plan:index:validate`
EXIT 0 (33 epics, 478 tickets). No generated TS diff (DTO unchanged).

## Overlap

Commit 5feb3ff on branch codegen/drift-and-contract-guards-2026-12-09 is the landed-elsewhere implementation of this ticket: it adds the SystemOne non-parity doc section to docs/guide/openai-compat.md plus one guard fixture (response_keys_are_answers_and_usage) in dto_tests, and marks the ticket done. This lane's copy (52084a66) covers the same wire truth with a dedicated docs page section, four fixtures (response keys, unknown request fields, score/noul shapes, choice criteria String-only) — 5feb3ff's single fixture plus its pre-existing unknown-fields fixture is a strict subset of this lane's four. Doc content: same six mismatches, both anchored; 5feb3ff additionally names the 501 decision_unsupported route behavior, which this lane states only via a [D] research anchor.
Overlap line (2026-12-09, verified against 5feb3ff and this worktree): exists only here — the four-fixture guard set (score/noul string-bool shape and choice-criteria-null fixtures; 5feb3ff pins only the response-keys guard) and the standalone page; exists only in 5feb3ff — the named 501 `decision_unsupported` error code and the note that the request accepts an optional `model` (response never echoes it; request struct `systemone.rs:67-76` in this tree), which this lane should carry over.
