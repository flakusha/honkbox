# FEAT: Paged KV restore for over-budget prompt prefixes

Status: in progress
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: every prompt token stays in attention for the whole request, or the request fails by name; no silent truncation, fake restore, or diagnostic-snapshot-only claim. Wrapper/vendor constraints (whole-sequence `state_seq_*` only, `cell_count > n_ctx` rejected, `PARTIAL_ONLY` SWA/recurrent-only) and head-dim/flash-attn constraints must be addressed; tests are deterministic with stubs, no GPU/model.
Verification: `cargo test --locked -p honkbox-llm-worker --lib` with stub backends; no GGUF, GPU or download at ticket stage.
Links: `.tmp/intercom/REVIEW-llamacpp-vulkan-perf-2026-12-03.md` (BLOCKER-SPILL-RESTORE + resolution), `TASK-llm-kv-spill-policy.md`, `TASK-llm-prefix-kv-reuse.md`, `TASK-persistent-prompt-kv-cache-integration-for-llm-chat.md`, `TASK-llama-cpp-slot-save-load-hooks-in-llm-worker.md`, `TASK-managed-llama-server-persistent-cache.md`, `TASK-inference-cache-correctness.md`, `FEAT-llm-bounded-full-prompt-fallback.md`, `vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`, `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/llama-kv-cache.cpp:2305-2381,2521-2578`, `llama.h:889-911`
Resources: stub backend, temp spill dir; no GPU, checkpoint or model download

## Evidence

- The landed `DropOldest` contract is explicitly lossy: `crates/llm-worker/src/kv_spill.rs:24-33,63-89,160-162` and `crates/llm-worker/src/backend.rs:1160-1166,1182-1183,1258-1264`. The `SpillFile` snapshot is diagnostic only and is never read back.
- The wrapper exposes whole-sequence `state_seq_get_data_ext`/`state_seq_set_data_ext` only (`vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`); restore replaces a sequence state, it does not merge a prefix (`llama-context.cpp:3873-3910`, `llama-kv-cache.cpp:2305-2381`).
- Upstream rejects a state whose `cell_count` exceeds the target cache size (`llama-kv-cache.cpp:2521-2526`) and replays absolute token positions from the snapshot (`:2542-2578`), so a prefix larger than `n_ctx` cannot be restored into the same budgeted context.
- `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` covers SWA/recurrent caches only (`llama.h:910-911`, `llama-kv-cache.cpp:2239-2241,2320-2322`); there is no generic KV-spill paging flag.
- `state_seq_save_file`/`state_seq_load_file` carry token arrays (`llama.h:889-903`, `llama-context.cpp:3973-4025`), but full-prompt load needs a second context sized to the whole prompt, defeating the VRAM budget `DropOldest` exists to respect.
- Flash attention/head dims: wrapper `with_flash_attn_type`/getter (`context/params/advanced.rs:19-28`) and `Auto|Disabled|Enabled` (`context/params/types.rs:70-79`); default is upstream `AUTO` (`context/params/mod.rs:701-705`, `llama-context.cpp:4430`). Quantized V cache + `AUTO` upgrades to `ENABLED` (`:4541-4549`), and `n_embd_head_k/v % ggml_blck_size(type_k/v)` is enforced at context creation when flash attention is not disabled (`:4552-4572`). Forcing `Enabled` changes Grok/tensor-split behavior (`:4478-4495`). The wrapper exposes no per-layer head dims or cache block size (`vendor/llama-cpp-4-0.12.0/src/model.rs:1863-1866`), so a paged layout must satisfy divisibility without changing default behavior.

## Acceptance criteria

- [x] All prompt tokens remain in attention for the full request, or the request fails with a named error identifying the unsupported prefix/budget; no partially attended successful response.
- [x] No fake restore: a diagnostic `SpillFile` snapshot is never presented as restored KV. If only the diagnostic path is available, the request fails by name.
- [x] The design names the vendor-layer change that satisfies the whole-sequence-only restore API, the `cell_count <= n_ctx` limit, the SWA/recurrent-only partial flag, and the head-dim/flash-attn divisibility constraint.
- [x] Deterministic stub-backed tests cover restored-and-attended over-budget prefix, named refusal when restore is unavailable, and unchanged default `Refuse`.
- [x] No silent truncation fallback when restore cannot be provided.

## Distinction from persistent-cache tickets

`TASK-persistent-prompt-kv-cache-integration-for-llm-chat.md`,
`TASK-llama-cpp-slot-save-load-hooks-in-llm-worker.md`,
`TASK-managed-llama-server-persistent-cache.md`,
`TASK-llm-prefix-kv-reuse.md` and `TASK-inference-cache-correctness.md` own
persistence and reuse of a resident prefix (save/load hooks, verified identity,
admission and bounded eviction). None restores tokens already dropped from
attention: this ticket requires full attention across the dropped prefix inside
a bounded context, not merely storing or reusing KV. Success is attention over
those tokens, not a cache hit or a restart-restore metric; no new response cache
or cross-request reuse is implied.

## Non-goals

Changing the landed lossy `DropOldest` contract, adding a second full-size context, or claiming a paged restore without attention-level evidence. See `FEAT-llm-bounded-full-prompt-fallback.md` for the alternative techniques.

## Verified (2026-12-19)

Outcome: named-refusal path plus design record; a real `llama.cpp` KV restore across an
over-budget prefix is NOT implemented because the vendor layer blocks it
(`crates/llm-worker/src/paged_kv.rs:1-61`). Status stays `in-progress`: no production KV
cache was restored and no fake/diagnostic restore is claimed.

Implemented at the wrapper/stub boundary:

- `crates/llm-worker/src/paged_kv.rs:1-61` design record names the four vendor constraints
  and the vendor-layer change each requires (whole-sequence-only `state_seq_*`,
  `cell_count <= n_ctx`, SWA/recurrent-only `PARTIAL_ONLY`, head-dim/flash-attn divisibility).
- `crates/llm-worker/src/paged_kv.rs:83-101` `VendorPagingCaps::LLAMA_CPP_0_12` records
  today: no chunked attention, head-dim divisibility not exposed.
- `crates/llm-worker/src/paged_kv.rs:109-219` `PagedKvRefusal` is a hand-rolled `Display` +
  `Error` enum; the named refusal names the prompt prefix tokens, `n_ctx`, over-budget
  tokens and the vendor work id.
- `crates/llm-worker/src/paged_kv.rs:255-331` `plan_paged_restore` plans host-held prefix
  pages (each `<= n_ctx` cells) plus the resident window for a capable backend, or refuses
  by name; `:348-357` `PagedPrefixAttention` is the stub-tested capability boundary.
- `crates/llm-worker/src/kv_spill.rs:15-24,42-49,60,70,154-161,173,196-201` adds opt-in
  `KvSpill::PagedRestore` (`paged_restore`); over-budget prompts return the named refusal
  before any lossy path; default `KvSpill::Refuse` behavior is byte-identical.
- `crates/llm-worker/src/backend.rs:1290-1300` documents that `PagedRestore` fails by name in
  the in-process wrapper and is never downgraded to `DropOldest`.
- `crates/llm-worker/src/lib.rs:9,406-409` exports `paged_kv` and documents the option.
- `crates/llm-worker/src/bounded_prompt.rs:25-28` links the decision gate to the `paged_kv`
  design record.
- Diagnostic `SpillFile` is never restored: the `PagedRestore` policy refuses in
  `plan_prompt_kv`; no code path reads `SpillFile`.

Tests (`crates/llm-worker/src/paged_kv.rs:358-574`):

- `stub_paged_restore_attends_every_over_budget_prefix_token`
- `stub_refuses_a_page_over_the_n_ctx_cell_limit`
- `vendor_without_chunked_attention_refuses_by_name_with_prefix_and_budget`
- `flash_attn_head_dim_refuses_when_not_divisible_or_unverifiable`
- `host_kv_ceiling_refuses_an_oversized_prefix`
- `under_budget_needs_no_paged_restore`
- `paged_restore_policy_refuses_by_name_in_llama_wrapper_and_keeps_default`

Gates (exact):

| Command | Exit | Result |
|---|---|---|
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-llm-worker --lib` | 0 | 108 passed, 0 failed |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-llm-worker --all-targets -- -D warnings` | 0 | 0 errors, 2 dependency warnings (`llama-cpp-sys-4` generated `bindings.rs:5609` function-pointer comparison) |
| `bun run plan:index:validate` | 0 | ok: validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

## Owed gates (2026-12-19)

- Real `llama.cpp` paged KV restore across an over-budget prefix: blocked on the vendor-layer
  changes named in the design record (`crates/llm-worker/src/paged_kv.rs:1-61`); not implemented.
- Real model/GPU attention-level evidence: `cargo test --locked -p honkbox-llm-worker --lib` is
  deterministic stub-only; a GPU/checkpoint smoke is owed when the vendor layer lands.
- `bun run test:server` — not run (out of scope; sibling lane owns server).
- `bun run check` — not run (out of scope).
- `bun run codegen:check` — not run (no DTO changes).

## Correction (2026-12-19)

Reviewer verdict `.tmp/intercom/REVIEW-wave13-2026-12-19.md` found wrong vendor
citations in the design record (`crates/llm-worker/src/paged_kv.rs:1-70`) and a false
`VendorPagingCaps` report claim. Re-verified against the vendor sources and corrected:

| Old citation | Corrected citation (verified) |
|---|---|
| `context.rs:1481-1520` | `vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520` (verified unchanged: `state_seq_get_size_ext`/`get_data_ext`/`set_data_ext`) |
| `llama-context.cpp:3873-3910` (whole-context state size/data) | `llama-context.cpp:3940-3972` (`state_seq_set_data` replaces one seq via `state_seq_read_data`) |
| `llama-kv-cache.cpp:2305-2381` (`build_graph_shift` etc.) | `llama-kv-cache.cpp:2676-2683` (`state_read_meta` clears destination seq with `seq_rm` before loading) |
| `llama-kv-cache.cpp:2521-2526` | `llama-kv-cache.cpp:2678-2681,2794-2797,2886-2889` (the `cell_count > cells.size()` guards) |
| `llama-kv-cache.cpp:2542-2578` (`state_write_meta` region) | `llama-kv-cache.cpp:2697-2733,2806-2813` (reads saved absolute `pos`, sets `ubatch.pos`/`cells.pos_set`) |
| `llama.h:910-911` | `llama.h:932-933` (`PARTIAL_ONLY` comment + define) |
| `llama-kv-cache.cpp:2239-2241,2320-2322` | `llama-kv-cache.cpp:2394-2396,2475-2477` (PARTIAL_ONLY early returns) and `llama.h:927-939` (only NONE/SWA_ONLY/PARTIAL_ONLY/ON_DEVICE flags) |
| `model.rs:1863-1866` (`n_head`) | `vendor/llama-cpp-4-0.12.0/src/model.rs:1717-1728,1861-1901` (exposed model dims; no per-layer head-dim or block-size accessor) |
| `llama-context.cpp:4541-4549` | `llama-context.cpp:4605-4614` (quantized V upgrades AUTO to ENABLED) |
| `llama-context.cpp:4552-4572` | `llama-context.cpp:4616-4636` (K/V head-dim `ggml_blck_size` divisibility checks) |
| `llama-context.cpp:4478-4495` | `llama-context.cpp:4542-4559` (Grok disables flash attention; tensor split requires ENABLED) and `:4479-4494` (AUTO default) |
| `llama.h:889-903` | `llama.h:911-925` (`llama_state_seq_save_file`/`load_file` signatures) |
| `llama-context.cpp:3973-4025` | `llama-context.cpp:4040-4112` (`state_seq_load_file`/`state_seq_save_file`) |

`VendorPagingCaps` claim corrected: no production type reports
`VendorPagingCaps::LLAMA_CPP_0_12`; the constant documents the wrapper capability shape,
and `LlamaCppLlm` refuses over-budget `PagedRestore` prompts by name through
`kv_spill::plan_prompt_kv` / `paged_kv::llama_cpp_refusal`. Status remains `in-progress`;
defaults unchanged; no vendor/Cargo edits.
