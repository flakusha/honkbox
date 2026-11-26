# TASK: Tool-call adapter provenance

**Status:** Not Started
**Priority:** medium
**Effort:** Small
**Epic:** epic-llm-training
**Tags:** llm, training, provenance, registry, determinism
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Record what a tool-call model actually is: base checkpoint, adapter, dataset
and tool-catalog hashes in the job sidecar, the registry row, and the
`/v1/chat/completions` response metadata. An adapter that drifts from the
catalog it was trained against must be detectable, not inferred.

**Context:** An adapter trained against one tool catalog must stay detectable after the catalog changes.
**Acceptance Criteria:**

- Job manifest carries `base_sha256`, `adapter_sha256`, `dataset_sha256`,
  `catalog_sha256` (catalog = frozen tool JSON Schemas + version hash).
- The merged GGUF's registry entry surfaces the same four fields; unknown
  values are absent, never guessed.
- `/v1/chat/completions` echoes the loaded model's catalog hash when known.
- A catalog-hash mismatch between model and active catalog produces a named
  warning in the response, not a silent call.

**Links:** `.tmp/research/discovery-toolcall-research-model-2026-11-30.md` §8
(S1, S5), `crates/registry/src/lib.rs`, `crates/llm-worker/src/lib.rs`.


git issue: fde5e8f
