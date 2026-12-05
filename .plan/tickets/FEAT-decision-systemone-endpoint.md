# FEAT: decision-model systemone endpoint

Status: in-progress
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: `POST /v1/systemone` answers typed choice/score/noul questions with zero generated text and advertises `decisions` in `/v1/capabilities`; non-decision models get a named 501, never a silent fallback.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run codegen:check`
Links: llama.cpp `tools/server/README.md` L1911-2051 (contract) + PR #29818; llama-swap v262 + PR #1197 (proxy passes it through unchanged); loop-lore `TASK-llama-cpp-decision-model-client-for-aux-classification` (consumer: per-question timeout + graceful null)
Resources: per-test temp model dirs; no GPU (stub pipeline answers canned decisions or 501)

## Change

- New DTOs in `crates/api-types`: `state` (string | object | chat-message array), `questions{id: choice{instructions, criteria map} | score{instructions, level descs low→high} | noul{...}}`; response `answers{id: choice{choice, probabilities, confidence} | score{...} | noul}`, `usage{input_tokens, output_tokens: 0}`.
- Option caps per model family (52 openjev-style, up to 255 laya-style per llama.cpp); document that probabilities are temperature-scaled and uncalibrated — cutoffs belong per model, not in the server.
- Errors: 400 invalid request (incl. video input — unsupported upstream), 501 non-decision model or image input without projector. Both are terminal for clients (no retry on same model).
- `FeatureFlags.decisions: bool` + per-model modality advertisement so llama.cpp-style discovery (`output_modalities: ["decisions"]`) works without probing routes.

## Acceptance detail

Unit tests cover choice/score/noul parsing, 501/400 degradation, and option-cap rejection; a stub-pipeline test pins `output_tokens: 0`. No generative fallback inside this endpoint — fallback lives in the caller.

## Outcome (decision-lane, 2026-12-05 — written, UNVERIFIED: no build/test by operator order)

Shipped `POST /v1/systemone` as a pure route over the stub pipeline: typed `choice`/`score`/`noul` questions over `state` (text | object | chat-message array), canned deterministic stub answers with `usage.output_tokens: 0`, `features.decisions` mirroring the serving predicate, and `modality.output: ["decisions"]` for `vllm-decision2` checkpoints. Named `systemone_invalid_request` 400s (incl. video/unknown parts, option-cap violations) and named `decision_unsupported` 501s (non-decision model, decision model without an inference path, swap-managed server, image input without a projector) — no generative fallback. Tests: DTO round-trip + validation/answer unit tests, plus `crates/server/tests/systemone.rs` (stub 200 incl. `output_tokens: 0`, 400s, both 501 arms, flag parity); `tests/capabilities.rs` pins flipped to `decisions: true` with the `/v1/systemone` path + `SystemOneResponse` schema cross-checks.

Gaps/risks: no `cargo` run here — `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run check`, `bun run codegen:check` must run before finalize; `packages/web-ui/src/gen/` TS was NOT regenerated (export list updated, needs `cargo test -p honkbox-api-types` to emit); live-model behavior is stub-only by design (no decision inference path exists in any worker), so no `#[ignore]` live test was added; `noul` abstain semantics and the `decisions` modality string are this ticket's readings of the upstream contract (vendored 0.11.0 tree only proxies the route) — the loop-lore consumer should confirm them.
