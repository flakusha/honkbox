# TASK: Speculative-decode acceptance matrix (MTP, eagle, dflash2)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: each draft type in the wild — qwen4exp MTP sidecars, Mistral-Small-4 eagle drafts, dflash2 sidecars, and the nvidia-issued draft pairs (e.g. Qwen3.5-4B target with a tiny draft) — is either accepted by the worker's spec-decode path with a logged tok/s delta, or loud-refused with the precise reason.
Verification: `cargo test --locked -p honkbox-llm-worker` matrix unit tests on synthetic draft fixtures; operator-run tok/s measurements logged to `.tmp/intercom/`.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §3 (spec-decode row), ticket 7; `BUG-llm-landscape-dflash2-draft-token.md`; `crates/llm-worker/src/spec_decode.rs` loud-refusal pattern; qwen4 research §3 (--spec-type draft-mtp, +22% blog claim, single data point).
Resources: synthetic draft/target fixture pairs; operator-run GPU timing; no downloads.

## Change

- Enumerate draft types and assert acceptance or loud refusal per type, keyed off registry draft classification (including the dflash2 fix).
- Wire the operator smoke to record draft-n, acceptance rate and tok/s delta per pairing.
- Keep refusals actionable (name the missing sidecar or unsupported type).

## Acceptance detail

- [ ] Matrix test covers all four draft types.
- [ ] Each real pairing smoked once with a logged number or a linked blocker.
- [ ] No silent fallback to non-spec decoding.

## Non-goals

No ash-side MTP drafting; no draft training; no new speculative algorithms.
