# TASK: LLM prefix-layout diagnostics

Status: proposed
Priority: P2
Epic: epic-prompt-layout-cache
Owner: unassigned
Acceptance: opt-in diagnostics report original rendered token count/hash, longest cached prefix, prefill tokens, and TTFT with bounded labels, while missing identity is `identity_incomplete` and admission/generation/response bytes remain unchanged.
Verification: `cargo test --locked -p honkbox-server --test prompt_layout_diagnostics`; `cargo test --locked -p honkbox-llm-worker --lib`; `bun run test:server`; `bun run codegen:check` if provenance fields change; `bun run lint:rs`
Links: `TASK-prompt-layout-shadow-transform.md`; `TASK-inference-cache-correctness.md`; `TASK-llm-prefix-kv-reuse.md`; `TASK-llm-prompt-cache.md`; `.tmp/research/prompt-reordering-promotion-candidates-2026-11-29.md` C1
Resources: stub/tiny local fixtures and per-test temp dirs; no shared global cache or GPU required for structural tests

## Change

- Add opt-in rendered-layout diagnostics without changing request/response
  behavior or cache keys.
- Report stable/volatile layout, rendered hash, longest cached prefix,
  prefill tokens, and TTFT through bounded metrics/logs.
- Document stable-prefix authoring without rewriting messages.
- Preregister minimum shared-prefix/prefill delta, sample size/confidence, and
  quality/safety tolerances before a transform experiment.

## Acceptance criteria

- [ ] Identical original prompts produce identical rendered hashes.
- [ ] One changed early token reduces LCP from the first differing block.
- [ ] Missing identity is a diagnostic miss, never a stable sentinel.
- [ ] Diagnostics do not alter admission, generation, response bytes, or keys.
- [ ] Workload evidence states whether the preregistered threshold is met.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

Never log prompt text or raw cache keys. Attached backends without local
token/prefix instrumentation are excluded.

## Non-goals

No reordering, cache writes, scheduler changes, or latency claim without a
measured workload.

git issue: b2501bf