# TASK: Gemma 4 tool-template parity through the merged GGUF

**Status:** Not Started
**Priority:** medium
**Effort:** Small
**Epic:** epic-llm-training
**Tags:** llm, tools, gguf, template, parity
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Merging a LoRA into GGUF can drop or rename the model's native tool tokens.
Prove the merged artifact still renders `tools_json` through its own chat
template and emits parseable tool calls before it is registered.

**Context:** LoRA merge can drop native tool tokens; registration must not accept a model that lost them.
**Acceptance Criteria:**

- Fixture: merge a tiny LoRA into a tool-capable GGUF (or use a pre-merged
  artifact) and load it through the in-process path.
- `tools_json` + `tool_choice_none` behave as on the base: template renders the
  tool block, calls parse, `tool_choice_none` suppresses them.
- Same round-trip for an LFM2.5 merge: `<|tool_call_start|>`/`<|tool_call_end|>`
  tokens survive and parse.
- A merged model whose template lost the tool block is refused at registration
  with a named error.
- Test runs without network and without the real 4B weights (tiny fixture or
  ignored-by-default parity case).

**Links:** `.tmp/research/llm-training-support-2026-11-30.md` §9 ("Merged GGUF
keeps native tool tokens"), `crates/llm-worker/src/backend.rs:213-233,265-297`.


git issue: 789abfe
