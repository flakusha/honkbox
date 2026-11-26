# TASK: Widen KV cache types (q4_0, bf16, iq4_nl)

Status: in progress
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `KvQuant` in `crates/llm-worker/src/lib.rs:279-298` widened to `q4_0`, `bf16`, `iq4_nl` through the existing `with_cache_type_k/v` safe builders; default stays F16; every added type ships with measured prefill-logit KLD vs f16 at 64K/128K and decode t/s from the step-1 harness on the operator GPU.
Verification: `cargo test --locked -p honkbox-llm-worker`, `bun run test:server`, `bun run lint:rs`; KLD + t/s runs from `TASK-llm-bench-harness.md`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 5, §3.1 (KV row), §3.3 tier 0 · config, §4 O-6, §2.2 sybil q8_0-regression note
Resources: upstream KV types at the pin (`-ctk/-ctv`, `common/arg.cpp:2364-2412`); `flash_attn_dequant.glsl` pattern for any new type; no new dependency, no download

## Change

- Wrapper already accepts any `GgmlType` for `with_cache_type_k/v`
  (`crates/llm-worker/src/backend.rs:398-406`); today only
  `KvQuant::{F16, Q8_0}` (research §3.1/§4 O-6). This is tier 0 · config —
  no vendor patch needed.
- Gate each type on the harness before default changes: sybil measured q8_0
  KV regressing 45.4 → 27.0 t/s on a hybrid model; keep F16 default until
  measured (research §2.2).
- bf16 KV additionally depends on upstream bf16 support landing
  (`43bd7a2a4` #32202 is post-0.12.0, research §3.2) — order this ticket
  after `TASK-vendor-llama-cpp-sys-bump-0.12.0.md` and re-check the delta.
- KVarN-style rotated types are a non-goal here (epic non-goals; research
  row 8).

## Acceptance criteria

- [ ] KLD table per type at 64K/128K vs f16 — NOT RUN at 64K/128K: model available locally (measurement not yet run); short-context KLD per type WAS measured 2026-12-03 (see Outcome).
- [ ] t/s before/after per type — NOT RUN (model available locally; measurement not yet run); any regression would disqualify the type from default consideration.
- [x] Default remains F16 in config and DTOs.

## Outcome

Compiled and gated (cargo check default + no-default-features variants, clippy -D warnings, cargo test llm-worker 48/48 + api-types 31/31 + server --bin honkbox 328/328, codegen:check, tsc, oxlint, dprint all green).

Enum/config widening landed. KvQuant (crates/llm-worker/src/lib.rs) widened F16,Q8_0 to + Q4_0, Bf16, Iq4Nl. All three are accepted by the vendored llama-cpp-4 0.12.0 wrapper safe builders (with_cache_type_k/v take GgmlType; Q4_0/BF16/IQ4NL confirmed at vendor/llama-cpp-4-0.12.0/src/quantize.rs:396) — no vendor patch, tier 0 config as predicted. backend.rs ggml_type maps all five; bytes_per_element rounds the 4-bit types (true 0.625 B/elem) UP to 1 so the VRAM clamp stays conservative; new KvQuant::ALL, label() (f16/q8_0/q4_0/bf16/iq4_nl) and parse() give config/capability/request layers one shared vocabulary. Default remains F16 in enum, config, DTOs.

Surfaces wired: [llm] kv_cache_quant (env HONKBOX_LLM_KV_CACHE_QUANT; invalid env spelling = warning + file value kept, unknown FILE spelling = fatal config error) as the GLOBAL default — per-slug cache.kv_quant still wins, a validated request override (features.kv_cache_quant) wins over both (TASK-llm-inference-feature-gating precedence). /v1/capabilities gains features.kv_quant (sorted; f16 always, widened types only when the real llama.cpp pipeline serves chat) and the chat routes validate request overrides against exactly that list (named capability_unavailable 400). Swap identity keys on the effective KV type, so an override never silently reuses a resident built with a different type.

KLD measured on a locally available Qwen3.5-9B Q4_K_M GGUF (AMD RX 7900 XTX RADV NAVI31, `scripts/llm-bench/kld-prompt.txt`, top-k 64, 16 steps, after fixing multi-ggml COMDAT folding in `0008`/`2101` and wiring `loaded.llm` into `honkbox logits`): `f16` vs `f16` determinism `0.000000` (PASS); `bf16` mean KLD `0.000134` / max `0.000536` (PASS); `q8_0` mean `0.000148` / max `0.000439` (PASS); `iq4_nl` mean `0.001963` / max `0.008319` (PASS); `q4_0` mean `0.003188` / max `0.012994` (PASS). 64K/128K long-context KLD and t/s sweep remain open; F16 stays the default.