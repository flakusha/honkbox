# BUG: prompt_tokens reports resident-window length, not true prompt length, on spill/prefix paths

Status: Done
**Scope:** F1 windows dir-fsync + F2 prompt_tokens true length
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: ChatResponse.prompt_tokens reports the true prompt token length on all paths (cold, KV-spill, prefix-hit); the logits-row index used for sampling is carried separately and never reused as the reported prompt length.
Verification: cargo test --locked -p honkbox-llm-worker; a test asserting prompt_tokens equals the full prompt length on the prefix-hit and spill paths (or the closest harness-supported equivalent)
Links: .tmp/intercom/REVIEW-review-fixes-2026-12-12.md F2 (crates/llm-worker/src/backend.rs:1221,1250,1513, review-fixes branch commit d7bc9b1, not yet on master)

## Finding (REVIEW F2, verbatim gist)

Second tuple element of prefill_text is now resident-window len (spill) / 1 (prefix hit) instead of prompt len. Sampling row (sample_idx = len-1, :1461) is now correct — that is the point of the fix — but the same value is reported as ChatResponse.prompt_tokens (:1513): a prefix-hit response now reports prompt_tokens: 1 and a spill reports only the resident window. Token accounting/billing consumers see wrong counts.

Severity: CONTRACT (med). Filed by lane followups-tickets-drift (2026-12-12) from the review-fixes review; the changed prefill_text code lives on the fix/review-fixes* branch and is NOT yet on master — this ticket tracks the contract fix to apply when that code lands, it does not fix master content.

## Change

- Carry both values out of prefill_text: the true prompt length (for reporting) and the logits-row/sample index (for sampling). Report the true length as ChatResponse.prompt_tokens on cold, spill, and prefix-hit paths alike.

## Acceptance criteria

- [x] prompt_tokens on a prefix-hit response equals the full prompt length (not 1).
- [x] prompt_tokens on a spill response equals the full prompt length (not only the resident window).
- [x] Sampling still uses the corrected last-row index (sample_idx = len-1 semantics preserved); cold-path counts unchanged.


git issue: e729953

**Resolved:** 2026-12-13 registry-driven close: git issue e729953 (registry tip: ba2cce36 Konstantin Fedotov Close issue)
