# TASK: MoE expert cache exposure (wrapper builder + llm-worker policy)

Status: in progress
Reopened 2026-12-19: The boxes themselves say NOT DONE / NOT RUN / out of this slice.
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: a safe-wrapper builder for `moe_cache_size` (and `--moe-cache-cpu-share` after the 0.12.0 bump) reachable from `crates/llm-worker` — never a raw struct write (`unsafe_code = "forbid"`, `AGENTS.md:55`) — plus llm-worker policy deriving cache bytes from residency `memory_demand`, CPU-MoE layer selection, and the share knob; measured decode t/s on a MoE model larger than VRAM vs fits-in-VRAM stock. Persisted heat profile out of scope.
Verification: `cargo test --locked -p honkbox-llm-worker`, `bun run test:server`, `bun run lint:rs`; bench numbers from `TASK-llm-bench-harness.md`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 3, §3.1 (expert-cache rows), §3.3 tier 2 · wrapper, §4 O-2, §5 items 1/10
Resources: `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/src/llama-moe-cache.cpp:16-155`, `common/arg.cpp:2727-2736`, `include/llama.h:400` (`moe_cache_size`, `[EXPERIMENTAL]`); `--moe-cache-cpu-share` arrives in 0.12.0 (#30966)

## Change

- The wrapper `llama-cpp-4` 0.11.0 exposes no builder for `moe_cache_size`
  (research §3.1 "Not reachable"). Vendor `llama-cpp-4` as a second
  `[[vendor.crate]]` with a `1100-…` patch adding the builder, or upstream
  it to llama-cpp-rs — decide by whether 0.12.0 already exposes it
  (research §5 item 1).
- `crates/llm-worker/src/lib.rs` (`LlmOptions:236-261`) → cache bytes,
  CPU-MoE layers, share; wire through `backend.rs` and `load_plan.rs`
  admission; VRAM loan against `crates/residency/src/memory_demand.rs`
  (research §4 O-2, vendored lane scope S–M).
- Policy defaults: fits-in-VRAM → stock (no cache), per Xxianna's
  auto-cache-vs-stock rule; persisted hot-expert profile (`moe-state.ini`
  style) explicitly out of scope.
- Expected gain is self-reported (1.7–2.4× decode for MoE models larger than
  VRAM; 1.0× when the model fits) and unmeasured on Vulkan + PCIe — the
  sched_copy_experts host readback path (§5 item 10) makes the number an
  open question, not a promise.

## Acceptance criteria

- [x] Builder lands without raw FFI writes in llm-worker (safe `with_moe_cache_size` from crate 0.12.0 + `with_moe_cache_cpu_share` from the vendored `1100` wrapper patch).
- [x] Admission accounts cache bytes before lease grant — wave24 D3 (2026-12-20): `LlmLoadPlan::memory_demand` books the device expert-cache reservation into `scratch_bytes` before the lease; see the Verified appendix below.
- [ ] Measured decode t/s — NOT RUN: a MoE GGUF IS available locally (discover with `honkbox models show`); measurement not yet run, so the gain numbers remain upstream self-reports, unmeasured on Vulkan + PCIe.
- [ ] Metrics: expert cache hit/miss counters — NOT DONE (out of this slice; llama.cpp exposes none of these to the wrapper today).

## Outcome

**Wrapper decision (research §5 item 1 answered):** `llama-cpp-4` 0.12.0 (registry → now vendored) DOES expose `with_moe_cache_size(usize)` (`src/context/params/advanced.rs:147`, crate docs cite #29887/#30112) — but NOT the CPU-share sibling: `llama_context_params.moe_cache_cpu_share` (vendored `include/llama.h:409`, upstream `--moe-cache-cpu-share` #30966) has no builder and the params struct is `pub(crate)`. So `llama-cpp-4` 0.12.0 is vendored as a second `[[vendor.crate]]` (sha256 `8f8a9e10a54b9075fa920b06f8677a3e2c5c0ac2b1fae4385551b0f65eef56e2`, verified from the static.crates.io tarball, byte-identical to the lock's registry checksum) with ONE patch `vendor_patches/1100-llama-cpp-4-moe-cache-cpu-share.patch` (layer F1, full header) adding `with_moe_cache_cpu_share(f32)` + getter in the crate's chainable `#[must_use]` style, panicking on out-of-`[0.0,1.0]` input (the config layer validates; a raw write would need `unsafe`, which is forbidden). The `prettyplease` re-resolution trap reproduced again on `cargo update -p llama-cpp-4`; the lock repair (bindgen 0.73.2 → prettyplease 0.3.0) re-applied; `cargo metadata --locked` parses.

**Feature gating** (per TASK-llm-inference-feature-gating decision): worker feature `moe-cache` (non-default; refuses a configured `[llm] moe_cache_*` LOUDLY at load when compiled out, `LlamaCppLlm::load`) forwarded by server feature `llm-moe-cache`, carried in server `default` (default-ON after the bump; unset config = upstream defaults, so defaulting changes nothing). `MOE_CACHE_COMPILED` mirrors `VISION_COMPILED`. Knobs are config-only — no request override, no admission-time override.

**llm-worker**: `LlmOptions.moe_cache: MoeCacheSettings { bytes, cpu_share }` (None = upstream defaults); `backend.rs::context_params` applies the builders behind `#[cfg(feature = "moe-cache")]` via a dedicated `apply_moe_cache` step; pure policy `moe_cache_bytes(configured_mib, vram_capacity_bytes, planned_vram_bytes)` — explicit MiB wins (0 = off), else ledger spare VRAM (capacity − planned) when BOTH figures exist and positive, else `None`. The auto arm currently resolves to `None` in the wiring (the pre-load plan has no VRAM figures until the GGUF header is probed — `load_plan.rs` notes that gap), so today only an explicit `[llm]` config reaches the context params; the helper is unit-tested for the day the header probe lands. No heat profile, no persisted state. Also fixed the stale `LLAMA_CPP_ENGINE_VERSION` (still said 0.11.0 after the bump).

**Config**: new `[llm]` table (`config/llm.rs`, registered with the `#[path = "config/llm.rs"]` harness pattern): `moe_cache_mib` / `moe_cache_cpu_share`, env `HONKBOX_LLM_MOE_CACHE_MIB` / `HONKBOX_LLM_MOE_CACHE_CPU_SHARE` (invalid env → warning + file value kept, house pattern; out-of-range share = fatal config error). `LoadedConfig.llm` → `main.rs` builds `MoeCacheSettings` → `CachePolicy::with_moe_cache` (swap loader) and `backends::make_llm` (CLI/eager/attached paths).

**Capabilities**: `features.moe_cache` (`crates/api-types/src/api/capabilities.rs`, ts-rs regenerated — `bun run codegen:check` green, gen diff +12 lines) = `MOE_CACHE_COMPILED && knobs.is_configured()`, via the pure `moe_cache_feature` builder unit-tested in the bin unittests (truth table: compiled-out always false; compiled-in false until a knob is set). The `[llm]` settings ride a `OnceLock` slot (`install_moe_cache_settings`, the `install_mesh_config` pattern) so `AppConfig` — rebuilt in ~44 test binaries — is not widened.

**Verification**: `sync --dry-run` converged; `cargo fmt --all -- --check` 0; `cargo clippy --locked -p honkbox-llm-worker -p honkbox-server --all-targets -- -D warnings` 0; `cargo test --locked -p honkbox-llm-worker` 24 passed (default AND `--features moe-cache`); server bin unittests filtered (`moe`) 2 passed — the unfiltered bin run still SIGSEGVs at teardown after all tests pass (pre-existing receipt `native-vulkan-test-teardown-sigsegv`, hit again as expected); `cargo check --locked -p honkbox-server --no-default-features` 0; `--no-default-features --features vulkan,llm-vision,barcode` (Vulkan+LLM WITHOUT llm-moe-cache) 0 — the feature compiles out honestly; `cargo build --locked -p honkbox-server` 0; `cargo check --locked -p honkbox-server --all-targets` 0; codegen + `bunx tsc --noEmit` + `bunx dprint check` green.

**Research §5 item 10 (Vulkan host-readback path)**: read in the vendored tree context — the 0.12.0 expert cache (`src/llama-moe-cache.cpp`) still routes misses through `sched_copy_experts`-style host readback of routing ids (upstream code unchanged in this slice), so the PCIe round-trip concern stands UNMEASURED here; no local t/s number exists (MoE GGUF available locally; measurement not yet run), so neither the >VRAM speedup nor the fits-in-VRAM ~1.0× claim is confirmed.
## Verified (wave24 D3, 2026-12-20 — tests written, not run)

Admission now accounts the `MoE` expert-cache bytes BEFORE the lease is granted, in `crates/llm-worker/src/load_plan.rs` only (no other file touched; no Cargo/feature changes; the measured-decode and metrics boxes above stay untouched).

- `moe_cache_demand_bytes` (`load_plan.rs:300`): when `LlmOptions.moe_cache.bytes` is unset the cache is disabled (upstream default) and the demand is byte-identical to the pre-MoE path; when set, it books `min(configured cap, expert-tensor bytes)` into `MemoryDemand.scratch_bytes` (`memory_demand` `load_plan.rs:318`, booking at `:333`) — the device-side context-allocation bucket — before `demand()`/`admit()`/`admit_as()` reserve from it.
- GGUF header probe `probe_expert_tensor_bytes` (`load_plan.rs:233`, std-only, GGUF v3, no new dependency): parses the KV section (`parse_kvs`, collecting `*.expert_count` / `*.expert_used_count` / `*.embedding_length` / `*.block_count` / `*.expert_feed_forward_length` by key suffix) then walks the tensor-info section summing the on-disk bytes of the expert stacks `ffn*_exps` (gate/up/down; router excluded) with the ggml type-size table `ggml_type_bytes` (`load_plan.rs:35`, same block layouts as the workspace reference decoders; unknown type ids book the F32 4-bytes-per-weight upper bound). The cache stores quantized tensors verbatim, so on-disk bytes is the bound — no DEQUANT_FACTOR multiplier on this arm.
- Sizing formula (header-derived arm): `expert_cache_bytes = Σ over ffn*_exps tensors of ceil(elements / values_per_block) × bytes_per_block` (exact on-disk expert-tensor bytes from the header); booked = `min(moe_cache.bytes, expert_cache_bytes)`.
- Fallback bound when the header cannot be read or parsed (missing file, non-GGUF, unsupported version, truncated): the configured cap itself, `moe_cache.bytes` — the exact hard allocation upper bound llama.cpp enforces (`with_moe_cache_size`), so it is conservative and never 0.
- Degraded scalar arm (KV section parsed but tensor walk fails, or a MoE-shaped header names no `_exps` tensor): `block_count × expert_count × 3 × embedding_length × expert_feed_forward_length × DEQUANT_FACTOR(4)`, with `expert_feed_forward_length` defaulting to `4 × embedding_length` and `expert_used_count` required present, non-zero and `≤ expert_count` for the bound to be trusted (`scalar_expert_estimate`, `load_plan.rs:169`). `expert_used_count` does not shrink the booked bound: eviction can still touch every expert, so the conservative bound uses `expert_count`.
- Tests (`load_plan/tests.rs:174-287`, deterministic, no GPU, synthetic GGUF header fixtures written to the residency test bucket): header-derived estimate + dense-tensor exclusion (`:174`), cap clamp (`:192`), scalar-formula degradation (`:204`), cap fallback for missing/non-GGUF/old-version headers (`:216`), non-MoE demand byte-identical with and without a KV ceiling (`:241`), zero booking for a non-MoE model with a cap (`:272`). Written, NOT run — no cargo in this lane; reviewer should run `cargo test --locked -p honkbox-llm-worker` (default and `--features moe-cache`) plus scoped fmt/clippy.