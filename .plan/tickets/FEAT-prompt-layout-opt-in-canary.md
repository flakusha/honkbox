# FEAT: Opt-in prompt-layout prefix-cache canary

Status: blocked
Priority: P3
Epic: epic-prompt-layout-cache
Owner: unassigned
Acceptance: an explicit server/model allowlist can serve a small transformed-prompt canary only after shadow quality/safety evidence and real embedded prefix reuse exist; default requests stay byte-identical and transformed state is isolated by scope/model/template/runtime/transform/image content.
Verification: `cargo test --locked -p honkbox-server --test prompt_layout_canary`; `cargo test --locked -p honkbox-llm-worker --lib`; `bun run test:server`; `bun run codegen:check`; `bun run lint:rs`; documented local canary with fixed versions/workload
Links: `TASK-prompt-layout-shadow-transform.md`; `TASK-llm-prefix-layout-diagnostics.md`; `TASK-llm-prefix-kv-reuse.md`; `TASK-inference-cache-correctness.md`; `TASK-generation-replay-endpoint.md`; `.tmp/research/prompt-reordering-promotion-candidates-2026-11-29.md` C4
Resources: isolated per-test cache roots/scopes and one approved local model; no CI model download or GPU required for structural tests

## Blockers

- Shadow quality/safety/tool/citation evidence is absent.
- `TASK-llm-prefix-kv-reuse.md` is now `Status: done` (landed with the ash-P1 host-KV work; evidence `.tmp/intercom/FIXED-ash-p1-land-2026-12-18.md`). `Status: blocked` stays: the shadow quality/safety evidence and the authenticated consumer scope are still missing.
- Current chat routes have no authenticated consumer scope source.

## Change if unblocked

- Add explicit request opt-in, server/model allowlist, operator kill switch,
  and a separate transformed-cache namespace.
- Key by rendered token identity plus decoded per-image content digests and
  verified model/tokenizer/template/projector/runtime identity.
- Persist original/rendered hashes, scope, transform version, and quality mode
  in provenance; serve newly sampled output only.
- Preregister sample size/confidence, TTFT/p95 threshold, CPU/token growth cap,
  and quality/safety/tool/citation tolerances.

## Acceptance criteria

- [ ] Default path remains byte-for-byte unchanged.
- [ ] Cross-scope/model/template/runtime/transform/image hits are impossible.
- [ ] Invalid tool/template/image input falls back before inference.
- [ ] Cold/warm/post-restart results are reported separately.
- [ ] Quality and safety meet preregistered non-regression thresholds.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

Absent scope means one server-owned namespace, never a wildcard. Attached
llama-server is excluded until equivalent local token/prefix instrumentation
exists.

## Non-goals

No default-on behavior, automatic message reordering, cross-tenant reuse,
complete-response replay, or promotion based on latency alone.

git issue: 03478d1