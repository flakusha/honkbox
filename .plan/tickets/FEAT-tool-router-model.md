# FEAT: Tool-router model registration

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** llm, tools, router, capabilities, grammar
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Register a 350M-class tool-call router as a first-class model: a closed
catalog (tool names + JSON Schemas), per-tool grammar, and a capability row
that advertises `tool_calling` honestly. This is the cheap tier; the 4B
discovery model is a separate row. Primary base `LFM2.5-350M` (BFCLv4 21.86,
SFT → 96–98% tool-call equivalence); fallback `FunctionGemma-270M`
(`.tmp/research/finetune-candidate-networks-2026-11-30.md`).

**Context:** The cheap tier is only useful if out-of-catalog calls are impossible by construction.
**Acceptance Criteria:**

- Registry entry records the catalog version hash and the tool grammar set.
- `POST /v1/chat/completions` with `tools_json` constrains output to the
  catalog via grammar; out-of-catalog tool names are impossible by
  construction, not filtered after the fact.
- Base-selection gate: the same 50-task slice runs on `LFM2.5-350M`,
  `FunctionGemma-270M` and `Qwen3.5-0.8B` before any SFT; the winner is pinned
  in the ticket before training.
- Abstention path (no-call/clarify) is representable and tested.
- Capability row reports the router tier; a missing grammar fails the load
  with a named error rather than falling back to free text.
- Serve path works CPU-only and under Vulkan with the same contract.

**Links:** `.tmp/research/discovery-toolcall-research-model-2026-11-30.md`
§3, §8 (S4), `crates/llm-worker/src/lib.rs:111-187`.


git issue: ef65d23
