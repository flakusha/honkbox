# TASK: Tier A tool routing — named tool choice + per-tool grammar

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-llm-training
**Tags:** llm, tools, grammar, routing, router, provenance
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Make the Tier A routing path real: when the caller (or the 270M router) has
already chosen a tool, the server must be able to constrain generation to that
tool's argument schema instead of clamping to `auto`. Today `tool_choice` is
clamped (`TASK-llm-tool-choice-contract`, done) and `tools_json` is passed
through unhashed (`crates/llm-worker/src/lib.rs:152,517`), so a chosen tool
cannot be enforced and a schema edit is invisible in provenance.

**Context:** `.tmp/research/tool-routing-rotation-gaps-2026-11-30.md` §1.2.
`json_schema` → GBNF conversion already exists (`crates/llm-worker/src/backend.rs:290-310`),
so the work is plumbing, not new conversion.

**Acceptance Criteria:**

- `ChatRequest` gains a named tool choice (e.g. `tool_hint: Option<String>`);
  the server maps `tool_choice: {"type":"function","function":{"name":…}}` to
  it instead of clamping.
- An unknown tool name is a named 400 (`InvalidRequest`), never a silent
  fallback to `auto`.
- With a named tool and no explicit `grammar`/`json_schema`, generation is
  constrained to that tool's `parameters` schema; explicit `grammar`/
  `json_schema` still win; Tier B (no name) is unchanged.
- `sha256(canonical tools_json)` and the selected tool name are reported in
  response metadata and the job bundle annotation, so an adapter/catalog
  mismatch is detectable (`TASK-toolcall-adapter-provenance`).
- `ToolCallingCapability` vocabulary and its tests are updated: named choice is
  honored for the in-process backend and still disclosed as clamped for the
  attached backend if that path cannot constrain.
- Stub pipeline tests: named tool produces exactly that call; unknown name
  400s; a schema that cannot convert is a named error; hash stable for the same
  catalog and different after an edit.

**Change:**

- `crates/llm-worker/src/lib.rs`: request field + grammar selection order.
- `crates/server/src/routes.rs` / `chat_prep.rs`: `tool_choice` mapping, schema
  lookup from `tools_json`, hash annotation.
- `crates/api-types/src/lib.rs`: capability vocabulary + response metadata.
- Tests in `crates/llm-worker` and `crates/server` (stub pipeline only).

**Out of scope:** the reroute map (loop-lore), catalog freeze artifact
(loop-lore), Tier B grammar, parallel tool calls.

**Links:** `.tmp/research/tool-routing-rotation-gaps-2026-11-30.md` §1.2;
`TASK-llm-tool-choice-contract.md` (done, "optional follow-up");
`TASK-toolcall-adapter-provenance.md`.


git issue: 7f1dcdc
