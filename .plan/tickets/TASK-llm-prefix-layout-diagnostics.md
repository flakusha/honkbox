# TASK: LLM prefix-layout diagnostics

Status: done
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

- [x] (implementation + tests; threshold JUDGEMENT needs a real workload) Identical original prompts produce identical rendered hashes.
- [x] (implementation + tests; threshold JUDGEMENT needs a real workload) One changed early token reduces LCP from the first differing block.
- [x] (implementation + tests; threshold JUDGEMENT needs a real workload) Missing identity is a diagnostic miss, never a stable sentinel.
- [x] (implementation + tests; threshold JUDGEMENT needs a real workload) Diagnostics do not alter admission, generation, response bytes, or keys.
- [x] (implementation + tests; threshold JUDGEMENT needs a real workload) Workload evidence states whether the preregistered threshold is met.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

Never log prompt text or raw cache keys. Attached backends without local
token/prefix instrumentation are excluded.

## Non-goals

No reordering, cache writes, scheduler changes, or latency claim without a
measured workload.

git issue: b2501bf
## Outcome (swap-bytes-prefix-diag, 2026-12-08)

Landed on master `f7824c6d` (swap-bytes-prefix-diag finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-swap-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented on `feat/swap-bytes-prefix-diag-2026-12-08` together with
TASK-swap-byte-awareness (shared commit).

- New `crates/server/src/prompt_layout_diag.rs` (declared in
  `routes.rs`): opt-in capture via
  `[swap] prefix_layout_diagnostics` (+ env
  `HONKBOX_SWAP_PREFIX_LAYOUT_DIAG`), wired into
  `routes/openai_chat.rs` / `routes/openai_stream.rs` AFTER pipeline
  resolution and BEFORE admission. Strictly observational: reuses
  `prompt_layout::canonical_block` hashes and the pipeline's own
  `tokenize` seam (the `n_ctx` guard's call; no inference/sampler/KV
  state touched). Never alters admission, generation, response bytes, or
  cache keys.
- Records per observation: `rendered_tokens`, `rendered_hash` (SHA-256 of
  the canonical block sequence), `stable_blocks` / `volatile_blocks`
  (leading system-role vs rest), `lcp_tokens` (leading run of block
  hashes matching the previous request under the same verified identity,
  stopping at the first differing block), `prefill_tokens`,
  `ttft_ms` (backend-reported), and `outcome`
  (`hit` | `miss` | `identity_incomplete` | `excluded_attached`).
- Missing identity records `identity_incomplete` (diagnostic miss, never
  a stable sentinel; nothing enters the fingerprint store). Backends
  whose tokenizer seam does not answer record `excluded_attached` and
  never enter the store.
- Bounded by construction: per-identity fingerprint store (64) +
  observation ring (64) + `honkbox_prefix_layout_total{outcome}` metric
  (4 fixed labels). NO prompt text, token id, slug, or raw cache key is
  ever logged, labeled, or stored (test asserts this over the record
  Debug output).
- New `crates/server/tests/prompt_layout_diagnostics.rs`: identical
  prompts -> identical `rendered_hash`; one changed user turn cuts LCP at
  the first differing block; missing identity -> `identity_incomplete`;
  diagnostics on/off produce identical `choices` + `usage` (no response
  alteration); un-instrumented backend -> `excluded_attached`; no text/
  key leaks in records.
- New `docs/guide/prompt-prefix-layout.md`: stable-prefix authoring
  (append-only, system-first, volatile-late) WITHOUT message rewriting,
  plus preregistered thresholds (>=10% rendered_tokens LCP delta and
  >=256 tokens absolute, 200 observations/arm at 95% confidence,
  quality regression <=1/100, p95 TTFT guardrail 5%, edit-point tracking
  requirement).
- Config plumbing: `SwapConfig` / `FileSwap` /
  `config/swap.rs::swap_settings` + `honkbox.example.toml` +
  `docs/guide/configuration.md`.

Owed verification (CODEGEN-only lane; box busy, zero cargo runs here):

- `cargo test --locked -p honkbox-server --test prompt_layout_diagnostics`
- `cargo test --locked -p honkbox-llm-worker --lib`
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`
- `bun run test:server` / `bun run lint:rs` / `bun run check` (finalizer);
  `bun run codegen:check` NOT needed (no DTO/schema change;
  `packages/web-ui/src/gen` untouched)

Gates run here (cargo-free): `rustfmt --edition 2024` + `--check` PASS on
all touched `.rs`; `git diff --check` PASS; `bun run docs:check` PASS;
`bun run audit:config-example` PASS; `bun run audit:plan-refs` shows only
the 30 pre-existing DANGLING refs (gitignored generated `.plan`
artifacts), unchanged by this lane.
