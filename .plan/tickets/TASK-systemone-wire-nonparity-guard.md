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

## Wire re-check 2026-12-18 (0.12.0 upstream, read-only, no gates run)

No gates, builds, tests, cargo, bun, markdownlint or vendor-sync commands ran for this section; everything below is a read of this worktree. Git state: not observed (no git-state command run).

Sources: **U** = `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/tools/server/` (`SD` = `server-decision.cpp`, `SC` = `server-context.cpp`, `RM` = `README.md`); **R** = this repo (`DTO` = `crates/api-types/src/api/systemone.rs`, `RT` = `crates/server/src/routes/systemone.rs`, `DOC` = `docs/guide/consumer-contracts.md`). The repo declares `vllm-decision2` as its decision architecture (`DTO:18`), so upstream rows use the `COMMON_DECISION_TYPE_VLLM_DECISION2` path: `strict_payload = true`, `n_options_max = 255` (`SD:160-164`).

| # | Field / behavior | Upstream 0.12.0 evidence | Repo evidence | Verdict |
|---|---|---|---|---|
| 1 | Request top-level keys | `state`, `questions`, optional `files` (aliases `images`, `audio`), `videos` rejected when non-empty; unknown keys are ignored (`SD:248-265`, `SD:451-465`, `RM:1930-1936`) | `model?`, `state`, `questions`, `#[serde(deny_unknown_fields)]` (`DTO:66-76`); `model` selects the catalog entry (`RT:156-161`) | upstream wider: R rejects documented media aliases and any unknown key with 400; R honors `model`, U ignores it |
| 2 | `state` accepted types | string, object or array; `null` only for lfm2-d1(-omni)/vllm-d3/lfm3-d1(-omni), not vllm-decision2 (`SD:247-253`); `{messages:[...]}` object is unwrapped for media (`SD:472-511`) | untagged `Text(String)` / `Object(BTreeMap<String,Value>)` / `Messages(Vec<ChatMessage>)` (`DTO:28-37`) | upstream wider: any array element, R only `ChatMessage`; the `messages` wrapper is special in U, a plain object in R |
| 3 | `questions` map | non-empty object (`SD:254-256`) | `BTreeMap<String, SystemOneQuestion>`; route rejects empty (`DTO:74-75`, `RT:48-50`) | same |
| 4 | `questions[].type` | `choice` / `score` / `noul`, required for vllm-decision2 (`SD:289-354`) | tagged enum, same three snake_case variants (`DTO:41-62`) | same |
| 5 | `instructions` | any JSON; under `strict_payload` non-empty string, object or array (`SD:272-280`) | `String`, required; route rejects empty/whitespace (`DTO:46,53,60`, `RT:63-65`) | upstream wider |
| 6 | `choice.criteria` | non-empty object; description may be `null`, string, object or array; at least 2 options (`SD:294-305`) | `BTreeMap<String,String>` (`DTO:48`); route enforces 2..=255 (`RT:66-74`) | upstream wider on description types; R wider on keys (empty key accepted) |
| 7 | `score` levels | field `criteria`, array of 2..10 descriptions, lowest first (`SD:311-325`, `RM:1944`) | field `levels`, `BTreeMap<String,String>`, documented 2..=255 (`DTO:51-56`), enforced 2..=255 (`RT:67`) | different shape; upstream narrower on count (max 10) |
| 8 | `noul.criteria` | optional object keyed only `false`/`true`, descriptions string/object/array (`SD:326-351`, `RM:1945`) | no `criteria` field on `Noul`; `deny_unknown_fields` rejects it (`DTO:58-61,66`) | upstream wider |
| 9 | `noul.instructions` type | any JSON (string/object/array) (`SD:272-280`) | `String` (`DTO:60`) | upstream wider |
| 10 | Option cap | `n_options_max = 255` for vllm-decision2 (`SD:160-164`), enforced (`SD:376-378`) | `SYSTEMONE_MAX_OPTIONS = 255` (`DTO:23`), enforced (`RT:67`) | same |
| 11 | Score level cap | 10 (`SD:317`) | 255 (`RT:67`) | R wider |
| 12 | Choice answer | `type`, `choice`, `probabilities`, `confidence` (`SD:1832-1836`, `RM:1976-1979`) | `Choice { choice, probabilities, confidence }` (`DTO:85-92`) | same |
| 13 | Score answer | `score` numeric expected level (can be fractional), plus `legend`, `probabilities`, `confidence` (`SD:1837-1858`, `RM:1980-1984`) | `Score { score: String, confidence: f64 }` only (`DTO:94-99`) | different shape |
| 14 | Noul answer | `noul` numeric probability of `true` (`SD:1810-1824`, `RM:1985-1986`) | `Noul { abstain: bool, confidence: f64 }` (`DTO:101-106`) | different shape |
| 15 | Response top-level | `model`, `answers`, `usage` (`SC:6608-6615`, `RM:2022-2048`) | `answers`, `usage` only (`DTO:118-125`) | different shape: R omits `model`; R response has no `deny_unknown_fields`, so an upstream `model` key is silently dropped on read |
| 16 | `usage` | `input_tokens` (prompt tokens of all questions), `output_tokens` always 0 (`SC:6611-6614`, `RM:1988`) | `input_tokens: u64`, `output_tokens: u64` (`DTO:109-116`) | same JSON shape |
| 17 | Non-decision model | 501 `This model is not a decision model` (`SC:6521-6524`) | named 501 `decision_unsupported` (`RT:26-27`, `RT:165-181`), architecture `vllm-decision2` (`DTO:15-18`) | same intent, different error text |

**Consumer risk.**

- R narrower than U (valid upstream payloads are rejected with 400): rows 1 (`files`/`images`/`audio`/`videos`, any unknown key), 2 (state arrays whose elements are not `ChatMessage`), 5 (`instructions` object/array), 6 (choice descriptions `null`/object/array), 8 (`noul.criteria`), 9 (`noul.instructions` non-string).
- R wider than U (accepts what upstream rejects): rows 7 (11-255 score levels), 11, and 6 (empty option keys); mostly harmless, but it hides invalid payloads until the model rejects them.
- Different shape (misread or silently dropped): rows 13-14 (numeric `score`/`noul` vs string/bool + confidence; a validating consumer discards these answers), 15 (`model` dropped silently); row 7 is a loud 400 in both directions, not silent.

**Old claim -> live reading (corrections only, nothing above rewritten).**

- Ticket Outcome line 40: "score answer string level + confidence `[V] systemone.rs:86-92`" -> live: 86-92 are the `Choice` answer fields (`choice`, `probabilities`, `confidence`); the `Score` answer is `DTO:94-99` (`score: String` at 96, `confidence` at 98).
- Ticket Outcome line 41: "noul answer `abstain: bool` `[V] systemone.rs:98-103`" -> live: 98 is `Score.confidence`; `Noul` is `DTO:101-106`, `abstain: bool` at 103.
- The same stale anchors are repeated at `DOC:160` and `DOC:162`; `DOC:148` (`DTO:118-125`), `DOC:151` (`DTO:67-76`) and `DOC:154` (`deny_unknown_fields`) still resolve.
- Ticket line 11 Links `systemone.rs:118-125,127+` resolves: response 118-125, `dto_tests` starts at 127.

**Proposed action (NOT done).**

- Decide the request allowlist: accept `files`/`images`/`audio`/`videos` as upstream does, or state explicitly in `DOC` that `deny_unknown_fields` rejects them (today the doc implies they are merely dropped).
- Decide `score` (request `levels` map vs `criteria` array; answer string + confidence vs numeric + `legend` + `probabilities`) and `noul` (`criteria` object; numeric vs `abstain` bool) alignment, or document a mandatory adapter on each side.
- Decide `model` in the response (add it) or document the silent drop (no `deny_unknown_fields` on `SystemOneResponse`); the acceptance of this ticket deliberately forbids adding it here.
- Review `choice.criteria` description types (`String` only) and empty-key acceptance against upstream.
- File a guard test that feeds the upstream README example (`RM:1996-2017`) to the request DTO and asserts the repo response keys, or narrow it to the agreed subset.
- Re-anchor the stale citations at ticket Outcome lines 40-41 and `DOC:160,162`.
