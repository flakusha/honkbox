# TASK: Tiered MoE expert offload for LLM worker

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: lane-llm-bench-moe (feat/llm-moe-tier-offload-2026-12-13)
Acceptance: per-slug offload tiers admit through residency, cold experts compute on CPU, tier placement is visible in metrics, and no request fails closed when a tier is unavailable.
Verification: `cargo test --locked -p honkbox-llm-worker`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/cuda-strata-inference-2026-11-25.md` §7.1, `TASK-llm-prompt-cache.md`, `crates/llm-worker/src/lib.rs`, `crates/residency/src/lib.rs`
Resources: stub backends only; no GPU, no model downloads

## Attribution

Policy idea from `Niko1221/Strata` (MIT — hot-expert residency with CPU fallback for cache-missed experts) and `RustingStudio/RustingStrata` (custom RustingStrata License 1.0, non-SPDX — ideas only, no code contact, no vendoring; its §2 forbids engine resale). Method: white-room. Tier policy and ledger are reimplemented against the `LlmPipeline` and residency `Lease` seams; no upstream code is copied. MIT sources would permit verbatim reuse with notice, but this ticket requires no copied text.

## Change

- Extend `LlmOptions` with offload tiers (`gpu_layers`, `cpu_hot_experts`, `disk_spill` bool) keyed by the existing `kv_cache_bytes` estimator family. Admission order stays Lease-first, then tier assignment.
- Add a small expert-load ledger beside residency, `(model, layer, expert)` to tier, LRU-evicted under VRAM pressure. No kernel work.
- Wire tiers through the existing llama.cpp split/offload knobs only; no custom CUDA, no NVRTC port. Vulkan-LLM stays deferred.
- Report tier hits/misses in the bounded kind-labeled metrics grid established by `TASK-llm-prompt-cache.md` (`honkbox_cache_hits_total` / `honkbox_cache_misses_total` pattern).

## Acceptance criteria

- [x] Over-budget tier assignment is refused before load with the exact error named; a budget too small for one token keeps one token (existing clamp contract).
- [x] Cold experts complete on CPU with no request failure; placement is observable in metrics.
- [x] Unit tests use `StubLlm` only; no GPU, checkpoint, or download in any test.

## Verified (2026-12-13)

- Branch `feat/llm-moe-tier-offload-2026-12-13` (from master `8c2efbe5`); scope kept to `crates/llm-worker/**` + this ticket. No new dependency, no server/api-types/vendor change.
- New `crates/llm-worker/src/moe_tier.rs`: `MoeTierSettings` (added to `LlmOptions` as `moe_tier`; the GPU tier is the existing `n_gpu_layers` knob), `plan_tiers` keyed by the `kv_cache_bytes` estimator family (named over-budget refusal; a budget too small keeps one expert, mirroring `clamp_n_ctx`), `ExpertLedger` (`(model, layer, expert)` to tier, LRU-evicted under VRAM pressure, hits/misses/eviction counters).
- Backend wiring through EXISTING llama.cpp knobs only: configured tiers default `moe_cache_cpu_share` to 1.0 in `apply_moe_cache` (cold experts compute on CPU, never fail the request); a configured `moe_tier` on a build without the `moe-cache` feature refuses loudly at load.
- Metrics: `ExpertLedger::prometheus()` renders the kind-labeled `honkbox_cache_hits_total`/`honkbox_cache_misses_total` grid pattern (`moe_tier_gpu`/`moe_tier_cpu_hot`/`moe_tier_disk` kinds). Caveat: the server `/v1/metrics` grid itself was out of this lane's file scope — the crate-side render is the tested observation surface; server consumption of the counters remains upstream wiring.
- Note 2026-12-13 (fix/moe-tier-metrics-labels-2026-12-13): the crate-side render now labels every series by what it counts — hits/misses stay in the established `honkbox_cache_hits_total{kind="moe_tier"}` / `honkbox_cache_misses_total{kind="moe_tier"}` families; per-tier placements moved to `honkbox_cache_placements{tier=moe_tier_gpu|cpu_hot|disk}` (gauge) and evictions to `honkbox_cache_evictions_total` (counter), each family grouped under its own `# TYPE` header (the old render put placement counts under the hits family and a hits sample after the misses TYPE header). No consumer outside this crate's tests existed, so no wire contract changed; the server `/v1/metrics` grid is untouched.
- Gates (CARGO_TARGET_DIR=/tmp/honkbox-lane-llm-2026-12-13, LIBCLANG_PATH=/usr/lib/llvm/23/lib64, clang 23.1.6, final rerun with all wiring in place): `cargo fmt --all -- --check` exit 0; `cargo test --locked -p honkbox-llm-worker` exit 0 (92 passed, 1 ignored — includes 10 `moe_tier` unit tests + the stub tier-completion test); `cargo clippy --locked -p honkbox-llm-worker --all-targets -- -D warnings` exit 0 (2 warnings only in generated `llama-cpp-sys-4` bindings.rs — not this crate's code).


git issue: dd3db32
