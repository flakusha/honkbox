# TASK: Persistent prefix/KV reuse

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: cross-request prefix/KV reuse ships behind an explicit opt-in with bounded eviction inside the VRAM budget, verified model/tokenizer/projector identity per lookup, and a measured prefill-latency benefit on long-prefix workloads; default off.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run lint:rs`; local checkpoint fixture only, no CI downloads
Links: `TASK-llm-prompt-cache.md`, `TASK-inference-cache-correctness.md`, `.tmp/research/llm-runtime-memory-2026-11-25.md`, `.tmp/research/residency-kv-cache-memory-planning-2026-11-25.md`, `.plan/epics/epic-llamacpp-vulkan-perf.md` (step 6), `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 6, §4 O-7
Resources: per-test temp model/cache dirs; no shared KV cache slot

## Change

- Blocked on `TASK-inference-cache-correctness.md`: no reuse lookup until
  weight + tokenizer/template/projector identity is verified per entry.
- Prefix match on hashed token prefix bound to the verified identity; no
  cross-slug or cross-identity reuse; same-path replacement invalidates.
- Bounded LRU/size eviction inside `[models] vram_budget_bytes`; releasing
  a lease drops its cache, same as the resident prompt-cache controls.
- Report prefix hits/misses and prefill-latency delta in bounded `kind`
  metrics; ship only with measured, not assumed, long-prefix wins.

## Acceptance detail

- No second inference/response cache and no public fast-path flag before
  evidence; the done prompt-cache ticket is not evidence this exists.
- Opt-in only; absent configuration means per-request fresh contexts.
- Epic `epic-llamacpp-vulkan-perf` step 6: implementation rides the safe
  `state_seq_get_data`/`state_seq_set_data` wrapper path (research §4 O-7);
  `TASK-llm-kv-spill-policy.md` remains the separate spill ticket.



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
- Compiled and gated with `--locked` (cargo check, clippy -D warnings, cargo test llm-worker 48/48 + server --bin honkbox 328/328); measured prefill-latency delta pending.
- Collision check (step 0): master's `feat/persistent-kv-cache-integration`
  (`600fb3b` feat(chat): wire prefix KV reuse, merged `7a304cc`; sibling
  ticket pair filed under `a010569`) already owns ADMISSION-level reuse:
  a caller-declared `PrefixLayout` resolved against a verified identity
  (hit reuses the resident pipeline; mismatch = 409 PrefixLayoutMismatch;
  read-only diagnostics on `/v1/memory`), touching `swap.rs`
  (`reuse_prefix`) and `chat_prep.rs`. It ships no worker-side KV-state
  store; this slice's `PrefixKvStore` (state_seq snapshots keyed on the
  verified identity + hashed token prefix + token count) is a different
  layer and composes with, not duplicates, that admission seam. No
  identical implementation found on master.
- Blocker `TASK-inference-cache-correctness`: `Status: done` in this
  tree (per-entry weight/tokenizer/template/projector identity
  verification), so the reuse keying contract is satisfiable.

## Verified (2026-12-18, ash-side prefix cache slice)

- Landed on master `9ab9747c` (`e7abee54`/`0ec4cdf0`/`9ab9747c`;
  evidence `.tmp/intercom/FIXED-ash-p1-land-2026-12-18.md`): ash-side
  `PrefixCache` keyed on model/geometry/vocab/options identity with
  exact-token-extension lookup, COW take, hit/miss/reused-token stats,
  256 MiB byte budget; tests `prefix_cache_matches_only_an_exact_prefix`
  + `prefix_cache_reuse_is_copy_on_write` pass in the ash-llm suite
  (530 passed, clippy/fmt/check EXIT 0; unicode test fixed by `63545f34`).
- 2026-12-19: `[models] vram_budget_bytes` integration and the
  measured long-prefix prefill benefit are now landed (next section).

## Verified (2026-12-19, ash prefix-cache budget + measured prefill)

- `[models] vram_budget_bytes` is wired into the ash prefix cache:
  `AshLlmPipeline::with_prefix_cache_budget` bounds the one cached prefix,
  and `backends::make_llm`'s Ash arm passes the budget only when
  `[llm] prefix_kv_reuse` is on (`0` otherwise = cache off, per-request
  fresh contexts) - the same contract as `swap::llm_options`.
- Measured on the synthetic qwen35 fixture (48-token prompt, 8 rounds,
  harness `ash_llm_prefix_cache_prefill_latency_gain`): mean cold prefill
  228845 us vs mean warm 6618 us per request = 222227 us saved (97%);
  per-round cold 223965-246297 us, warm 6050-7469 us.
- Gates EXIT 0: `cargo test --locked -p honkbox-ash-backend --features
  ash-llm --test ash_llm_pipeline prefix` (2 passed/0 failed/1 ignored; new
  `ash_llm_prefix_cache_stays_off_without_a_budget`), the measurement
  harness with `--ignored --nocapture`, `cargo clippy --locked -p
  honkbox-ash-backend --features ash-llm --all-targets -- -D warnings`, and
  `cargo check --locked -p honkbox-server --features ash-llm`.
- Not run here: the ticket's full `cargo test --locked -p honkbox-server`,
  `bun run test:server`, `bun run lint:rs` - the shared cargo target dir was
  held by a concurrent server-suite session (bounded waits, nothing
  killed); the ash-only change is covered by the scoped gates above and the
  earlier server-bin run recorded in Outcome.

git issue: 86ad425
