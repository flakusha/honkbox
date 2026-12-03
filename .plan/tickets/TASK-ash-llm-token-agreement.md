# TASK: Token-level agreement test Ash vs llama.cpp

Status: in progress
Priority: P1
Epic: epic-ash-llm-e2e
Owner: finalize-ash-e2e
Acceptance: greedy argmax sequence equality over N tokens (Ash vs llama.cpp, same GGUF + prompt) using the `steps[].sampled` field of the same dumps as `TASK-ash-llm-kld-parity`; strict equality for exact-match asserts with a bounded-KLD fallback for float-drift cases. Research action A5 — cheaper sibling of the KLD gate on the same artifacts.
Verification: same ignored opt-in command as `TASK-ash-llm-kld-parity` (`--include-ignored`, GPU-required)
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §3 A5, §4 row 5; `scripts/llm-bench/kld.ts` dump format (`steps[].sampled`); `TASK-ash-llm-kld-parity.md`; `FEAT-ash-qwen35-dense.md`
Resources: GPU opt-in `--include-ignored`; local fixture via `HONKBOX_ASH_QWEN35_MODEL`; no CI downloads

## Change

- Add the token-agreement assert alongside the KLD parity test: exact argmax sequence equality first, fall back to the KLD bound where float drift breaks exactness.

## Acceptance criteria

- [ ] Greedy argmax sequences agree over N tokens on the shared fixture, or the drift case is bounded and documented (assert landed; no Ash sequence exists yet — blocked on `FEAT-ash-llm-decode-e2e.md`).
- [x] Runs as part of the same opt-in parity command (no separate download or fixture).

## Outcome

2026-12-03: `tokenAgreement` in `scripts/llm-bench/ash-parity.ts` compares the
`steps[].sampled` sequences of the two dumps taken by `bun run test:ash:llm:parity`.
Exact equality passes; a divergence is accepted only as a float-drift case (the
KLD gate passes on the common prefix) and reports the first diverging step; a
divergence outside the KLD bound or an empty sequence is a named mismatch.
Covered in `scripts/llm-bench/ash-parity.test.ts`. The real-model comparison has
no Ash leg until `FEAT-ash-llm-decode-e2e.md` clears its blockers.
