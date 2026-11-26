# TASK: LLM inference feature gating — cargo features vs request API

Status: done
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: a written design decision (this ticket's Outcome) applying the rule — build-affecting knobs (code/vendored-kernel presence, e.g. `llm-moe-cache`, `llm-spec-decode`) are compile-time cargo features forwarded to `server` features like the existing `server/vulkan → sd-core/vulkan` pattern; per-request-safe runtime knobs (e.g. `spec_decoding: {enabled, max_draft}`, `kv_cache_quant`) are a validated request `features` field checked against `/v1/capabilities` — with DTO/codegen/tests acceptance and the precedence rule: config default < request override, never above advertised capability.
Verification: `bun run codegen:check`, `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run lint:rs`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §3.3 tiers 0/2 (which knobs are config vs build), §4 O-2/O-5/O-6; `FEAT-llm-capabilities-surface.md` (flags this gating validates against); `AGENTS.md:18` (feature forwarding pattern)
Resources: operator axis 3 "activation/deactivation as features or request API"; design ticket — implementation slices spun out after the decision

## Change

- Inventory the lane's knobs and classify each:
  - Build-affecting → cargo feature gating the vendored code path
    (`llm-moe-cache` wrapper builder presence, `llm-spec-decode` wiring);
    server features forward worker features so `/v1/capabilities` derives
    from the compiled truth.
  - Per-request-safe → `features` field in the chat/completions request DTO
    (`spec_decoding: {enabled, max_draft}`, `kv_cache_quant`), validated at
    admission against `/v1/capabilities`; unknown or unadvertised values are
    a 400, never a silent clamp.
- Precedence rule: config default < request override; a request override may
  only narrow within the advertised capability envelope, never exceed it.
- DTO/codegen/tests acceptance: `crates/api-types` DTO for the `features`
  field, ts-rs export + `bun run codegen:check`, server test asserting
  reject-above-capability and accept-within-capability.
- No runtime toggling of anything requiring a context rebuild without a
  reload path documented (KV type changes rebuild the cache).

## Acceptance criteria

- [x] Decision table in Outcome: every knob named with its axis (cargo vs request).
- [x] Request override above advertised capability is rejected by test.

## Outcome (design decision)

Grounded in `crates/llm-worker/src/lib.rs:236-298` (`LlmOptions`, `KvQuant`),
`crates/llm-worker/src/backend.rs:140`, `:398-406` (what we set today:
`with_n_gpu_layers`, `with_n_ctx`, `with_cache_type_k/v`, `with_offload_kqv`),
`crates/server/Cargo.toml` `[features]` (the `vulkan` /
`honkbox-llm-worker/llm-vulkan` forwarding pattern, `llm-vision` →
`VISION_COMPILED`), and `crates/server/src/routes/capabilities.rs:148`
(`capabilities_document` derives every flag from compile probes or live
state, never prose). Research: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md`
§3.3 tier table.

### Cargo features to add (server crate, forwarding pattern)

- `llm-moe-cache = ["honkbox-llm-worker/moe-cache"]` — compiles the
  `moe_cache_size` wrapper builder (vendored `llama-cpp-4` patch or upstream
  0.12.0 builder). Default ON once the bump lands; off = builder absent.
- `llm-spec-decode = ["honkbox-llm-worker/spec-decode"]` — compiles the
  `MtpSession`/`Eagle3Session` wiring. Default OFF until
  `TASK-llm-speculative-model-draft.md` shows measured acceptance.
- KV widening (q4_0/bf16/iq4_nl) needs NO feature: it rides the existing
  wrapper builders that are always compiled; only the enum widens.
- Both server features forward to worker features so `cfg` probes (mirroring
  `VISION_COMPILED`) stay compile-time truth for `/v1/capabilities`.

### Request DTO shape

`ChatRequest` / `OpenAiChatRequest` gain an optional, default-empty
`features` object (serde `#[serde(default, skip_serializing_if)]`, ts-rs
exported via `crates/api-types`):

```jsonc
"features": {
  "spec_decoding": { "enabled": true, "max_draft": 4 },
  "kv_cache_quant": "q4_0"
}
```

Validation error = the existing named-400 shape, not a new envelope:
`OpenAiError { error: { message, type: "invalid_request_error", param:
"features.kv_cache_quant", code: "capability_unavailable" } }` (400), same
pattern as the `vision_unsupported` 400 the text-only build answers
(`capabilities.rs:311`, `backend.rs`).

### Decision table

| Knob | Axis | Rationale | Request override | Context rebuild |
|---|---|---|---|---|
| MoE expert cache size (`moe_cache_size`) | cargo `llm-moe-cache` + config-only | bytes reserved at context creation; needs admission-plan bytes (`memory_demand`), not a per-request switch | none | load-time (new context) |
| MoE cache CPU-share (`--moe-cache-cpu-share`) | config-only | placement policy set at load; no code gating after the 0.12.0 bump | none | load-time |
| Flash-attention type | config-only | wrapper `with_flash_attn_type` exists today, unset (`backend.rs`); changes kernel selection per context | none (until measured) | load-time |
| Fit params (`-fit` family) | config-only | load-time VRAM fit; wrapper `fit::{get_device_memory_data, fit_params}` | none | load-time |
| KV cache quant type | config-only default + per-request `features.kv_cache_quant`, narrow only | cache element type is per-context; request may narrow within advertised types (research: F16 stays default until measured; q8_0 regressed 45.4→27.0 t/s in sybil's data) | narrow to an advertised type, never above | yes — cache rebuild (new context); documented as reload |
| Spec decoding MTP/EAGLE3/DFLASH | cargo `llm-spec-decode` + per-request `features.spec_decoding` | drafting code must be compiled (session objects); enablement is safe per request | enable within advertised modes; `max_draft` ≤ advertised bound | draft session create (cheap, no KV rebuild); disable = none |
| Max draft depth | per-request only | pure runtime knob under a compiled spec-decode; adaptive controller owns it later | set ≤ `n_draft_max` | none |
| Prefix/KV reuse | config-only | state_seq capture/restore is a server-managed store with identity checks (`TASK-inference-cache-correctness` gate) — never caller-directable | none | none (store managed) |
| ngram-mod spec | config-only | draftless spike knob (`TASK-llm-speculative-decoding-spike`), opt-in default off | none until promoted | none |
| KV offload (`offload_kqv`) | config-only | cache-in-RAM vs VRAM is an admission/re residency decision (`LlmOptions:247`), bytes booked at load | none | load-time |

### Precedence rule

Config default < request override; a request override may only narrow within
the capability envelope `/v1/capabilities` advertises (types, bounds), never
exceed it; anything above is the named 400. No knob is both compiled out and
request-toggleable.
- [x] No knob both compiles out and remains request-toggleable.

## Outcome (implementation)

Landed in this slice (with TASK-llm-kv-type-widening): the request-side
half of the design decision.

- **Request DTO**: `features: { spec_decoding?: {enabled, max_draft?},
  kv_cache_quant?: string }` added to BOTH the native `ChatRequest` and
  `OpenAiChatRequest` (crates/api-types, ts-rs + utoipa regenerated).
  `#[serde(deny_unknown_fields)]` on the features object — an unknown knob
  is a deserialization 400, never a silent ignore; both surfaces share the
  same `RequestFeatures` type.
- **Shared admission gate**: `chat_prep::validate_features` (one function,
  both DTO adapters) validates against `LlmFeatureAdvertisement` — the
  SAME derived struct `capabilities_document` publishes
  (`llm_feature_advertisement(config)`), so gate and document cannot
  drift. Violations are the named 400: `invalid_request_error`,
  `param: "features.<field>"`, `code: "capability_unavailable"` (OpenAI
  envelope via `openai_error_param_response`; native route gets the
  plain-text equivalent). kv_cache_quant must parse AND be in the
  advertised `features.kv_quant` list; spec_decoding.enabled requires
  `features.spec_decoding.enabled`; max_draft must be <= the advertised
  bound (0 advertised → any >0 rejected).
- **spec-decode compile truth**: empty non-default `spec-decode` feature
  on honkbox-llm-worker, forwarded as server `llm-spec-decode` (NOT in
  defaults); `SPEC_DECODE_COMPILED` probes feed
  `features.spec_decoding { enabled: false, max_draft: 0 }`. The gate
  tests pin the compiled-out rejections; enablement (MTP/EAGLE3/DFLASH
  wiring + measured acceptance) lands with step 5
  (TASK-llm-speculative-model-draft), which flips the advertisement and
  the gate together.
- **Effect + precedence**: config default ([llm] kv_cache_quant, per-slug
  cache.kv_quant) < request override, never above advertised. The
  override rides `SwapManager::get_for` into BOTH the loader and the
  identity key (`identity_options` carries the effective kv_quant), so a
  resident built with a different KV type is NEVER silently reused — the
  differing generation is evicted and reloaded explicitly (documented on
  `get_for`). When no swap manager exists (startup static pipeline), a
  disagreeing override is an explicit 409 "requires reload" on both
  surfaces — no silent reuse of the configured-type pipeline.
- **Tests**: capability truth tables (kv_quant list sorted/backend-gated;
  spec advertisement = compile probes), validate_features unit tests
  (within accepted / above rejected / spec compiled-out / max_draft>0 /
  unknown field deserialization), api-types DTO parse tests, config
  parsing tests, swap policy precedence tests.
- MoE cache stays config-only (no request override) per the decision
  table; ngram-mod and prefix-reuse untouched.

**Step 5 update (TASK-llm-speculative-model-draft):** the
`spec_decoding` enablement half has now landed (compiled & gated with
`--locked`, default + no-default-features variants, clippy, tests, codegen:check): the worker `spec-decode` feature
carries real draft-session wiring, `[llm.spec_decode]` +
`HONKBOX_LLM_SPEC_*` configure it, `features.spec_decoding {enabled,
max_draft}` admission validates against `capabilities.features.
spec_decoding` (compiled AND configured truth, bound = configured
`n_draft_max`), and the per-request knob rides the worker request with
config default < request override, never above the advertised bound.
