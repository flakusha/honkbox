# TASK: Over-budget KV policy (Refuse default, lossy drop-oldest opt-in)

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a `KvSpill` policy enum defaults to current `Refuse` behavior, lossy `DropOldest` is operator opt-in with a warning naming permanently dropped tokens, and one test proves over-budget prompts generate with that loss named while `Refuse` fails.
Verification: `cargo test --locked -p honkbox-llm-worker`
Links: `.tmp/research/cuda-capyflash-infr-2026-11-25.md` §9.3, `TASK-llm-prompt-cache.md`, `crates/llm-worker/src/lib.rs`
Resources: stub backends, mmap temp dirs; no GPU, no model downloads

## Attribution

Spill-ladder idea from `ValerioDolci/capy-flash` (Apache-2.0 — VRAM to RAM to disk context cache for oversized contexts). Method: white-room. Policy enum, spill accounting, and tests are honkbox-original against the existing `clamp_n_ctx` seam; no upstream code copied.

## Change

- Add `KvSpill` policy enum (`Refuse` preserves current behavior; `DropOldest` permanently drops oldest prompt tokens; KV snapshot is diagnostic only). Default `Refuse`; `DropOldest` is operator opt-in with a response-path warning and logged spill event.
- Implementation order: policy enum plus `Refuse` path first (no-op, documents the seam) before any mmap code.
- Measure spill count and spill bytes in bounded metrics.
- Same test, two policies: prompt just over budget generates under `DropOldest` with oldest tokens named as dropped, fails under `Refuse`.

## Acceptance criteria

- [x] Default behavior is byte-identical to today (Refuse path, clamp + named failure).
- [x] Spill events are logged and metered; no silent disk use.
- [x] No GPU, checkpoint, download, or shared global in any test.



## Outcome (implementation)

Landed in this tree (worker + server wiring):

- Worker: new `kv_spill` module (`KvSpill::{Refuse,DropOldest}` policy enum,
  `plan_prompt_kv` pure seam at the `clamp_n_ctx` site, diagnostic temp-file
  `SpillFile` snapshot via `state_seq_get/set_data_ext`, never restored)
  and `prefix_kv` module (bounded-LRU `PrefixKvStore` keyed on the
  server-verified identity + hashed token prefix + token count, counters,
  `forget_identity`). `LlmOptions` gained `kv_spill` + `prefix_kv`;
  `LlamaCppLlm` routes plain-text prefill through `prefill_text`
  (restore-on-hit / capture-on-miss / drop-oldest-on-over-budget), speculative
  path unchanged. Default `Refuse` is byte-identical to the historical
  "fills n_ctx" named failure; every drop-oldest event is logged, counted,
  and named as permanent token loss on the response path.
- BLOCKER-SPILL-RESTORE (review 2026-12-03): no wrapper path restores a
  prefix larger than `n_ctx`; `DropOldest` is generation-only and never
  claims full-prompt attention.
- Server: `[llm] prefix_kv_reuse` (env `HONKBOX_LLM_PREFIX_KV_REUSE`, env
  overrides file, invalid -> warning), `CachePolicy::with_prefix_kv_reuse`
  wired in main.rs; `chat_pipeline` now returns `ChatPipeline { pipe,
  identity }` with the verified identity feeding `prefix_kv_identity` on
  the worker `ChatRequest` (native, OpenAI-compatible, residency test
  literal). Spill policy is worker-config-only (load-time), not
  request-directable, per the gating decision.
- Tests: policy seam round-trip + over-budget Refuse/DropOldest (worker),
  store unit tests (keying, LRU eviction under a 250-byte budget, recency
  refresh, replace-in-place, identity forget, hit/miss counters), config
  file-key parse test.
- Compiled and gated with `--locked` (cargo check, clippy -D warnings, cargo test llm-worker 48/48 + server --bin honkbox 328/328).

git issue: f28efde
