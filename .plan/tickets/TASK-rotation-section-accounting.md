# TASK: Rotation-shaped prompt accounting

**Status:** Not Started
**Priority:** medium
**Effort:** Small
**Epic:** epic-llm-training
**Tags:** llm, context, rotation, tokens, provenance, prefix
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

The harness rotates context (summary + recent turns, older turns dropped) but
honkbox reports nothing about the shape of the prompt it received, so neither
the harness nor a training export can tell whether a prompt was rotated, how
many tokens each block cost, or whether the summary sits in the stable prefix.
Add opt-in per-block token accounting and a rotation-shaped render parity
check — the serving side of the S6 rotation gap.

**Context:** `.tmp/research/tool-routing-rotation-gaps-2026-11-30.md` §2.
Composes with `TASK-llm-prefix-layout-diagnostics.md` (cache identity, LCP,
prefill) without duplicating it: this ticket owns block boundaries and
rotation parity, not cache lookups.

**Acceptance Criteria:**

- With an opt-in request flag, the response metadata reports per-block token
  counts (system/tools, summary, retained turns, current turn) from the same
  tokenizer used for the render; the counts plus special tokens reconcile with
  `prompt_tokens` exactly.
- Each block reports a rendered hash; changing only the current turn leaves the
  system/tools and summary hashes unchanged; dropping a middle turn changes
  only the blocks after it.
- A rotation-shaped fixture (system + tools + summary + two recent turns) renders
  deterministically through the model's own chat template, byte-identical
  across runs.
- Absent the flag, behavior, bytes, and timing are unchanged; no prompt text is
  logged.
- Stub-pipeline tests cover the reconciliation, the stable-prefix hashes, and
  the deterministic render; no GPU required.

**Change:**

- `crates/llm-worker/src/lib.rs`: block accounting + hashes behind a request
  flag; reuse the existing tokenizer pass.
- `crates/server/src/routes/chat.rs` (+ `api-types`): surface the report in
  response metadata; document the stable-prefix authoring rule (summary and
  tools before volatile turns).
- Tests in `crates/llm-worker` and `crates/server`.

**Out of scope:** reordering messages, cache writes, compaction itself (the
harness owns it), rotation-behaviour training data (loop-lore).

**Links:** `.tmp/research/tool-routing-rotation-gaps-2026-11-30.md` §2;
`TASK-llm-prefix-layout-diagnostics.md`; `TASK-llm-prefix-kv-reuse.md`.


git issue: 488c011
