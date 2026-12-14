# EPIC: Qwen4 support

Status: in-progress
Priority: P0
Owner: unassigned
Research: `.tmp/research/qwen4-support-2026-12-05.md` (family facts and ticket breakdown); `.tmp/research/ash-moe-engram-cpu-offload-2026-12-11.md` (host sparse weights, routed-expert CPU placement, DeepSeek Engram comparison)

## Scope

Ship Qwen4-35B-A3B (the only open Qwen4 release as of 2026-12-05, with
`ggml-org/Qwen4-35B-A3B-GGUF` day-0 quants) end to end: first on the vendored
llama.cpp path (vendor rev bump + registry/worker/capabilities acceptance),
then as an ash-native family module on top of the existing `qwen35` dense+GDN
work, then docs/research follow-ups.

Grounded upstream facts (research §3): llama.cpp PR #33626 "model: qwen4" by
ngxson, opened 2026-12-03, **merged as commit `74e7f44`**, first shipping in
**v1.1.1**. There is **no `LLM_ARCH_QWEN4`** — support lands by extending the
existing `qwen4exp` arch (a `case 40: LLM_TYPE_35B_A3B` in `load_arch_hparams`,
dense `ffn_gate/up/down` allowed when `n_expert == 0`, division by
`max(n_expert_used,1)`, chat-template + vocab wiring). The vendored
`llama-cpp-sys-4` **0.12.0** tarball (llama.cpp `1c2adc75f`) accepts only
`case 48` in `src/models/qwen4exp.cpp:168-171`, so Qwen4 GGUFs fail to load
today. **0.12.0 is the latest crates.io release** (checked 2026-12-05), so the
bump must move the vendor manifest to an upstream git rev ≥ `74e7f44` with the
patch stack regenerated — a plain version bump is not the path.

Ash side: Qwen4 vs the shipped `crates/ash-backend/src/llm/qwen35*` adds
hyper-connections (4 residual streams, `hc_lowrank: 256`), the QSA indexer +
sparse attention (groups of 4 tokens, ≤512 groups ⇒ ≤2048+3 selected tokens),
MoE 256 routed / 8 active + 1 shared expert with sigmoid output gate, the
~20.5B PLE n-gram table (layer 2, 16 lookups/token), interleaved partial mrope
(theta 10M), and an optional MTP draft layer.

## Phases

1. **llama.cpp path** — vendor rev bump to ≥ `74e7f44` (v1.1.1), then
   fixture-driven registry/worker acceptance, capabilities advertisement,
   chat-template parity, and a conditional MTP-sidecar classification fix.
2. **ash-native path** — `ash-backend::llm::qwen4` skeleton with synthetic
   CPU proofs (independent of phase 1), then QSA sparse attention, MoE, shared
   sparse host storage/PLE, routed-expert CPU offload, and optional MTP drafting.
3. **docs/research** — successor-watch note and the post-bump Vulkan perf
   baseline that decides whether the ash path goes beyond correctness.

## Non-goals

- Dense/Coder/Embedding/Rerank/Omni/TTS/Qwen-Image Qwen4 successors: none are
  open as of 2026-12-05 (HF API-verified absence); watch-only, no speculative
  implementation.
- Qwen4-Max (API-only, no weights): not a honkbox target.
- Interleaved-mrope **vision encoder kernels** in ash: mmproj stays on the
  llama.cpp mtmd path in the first pass; VL-in-ash is deferred.
- Ash MTP drafting and KV-spill integration stay out of the first pass
  (research §5); they are gated behind the QSA/MoE/PLE kernels.
- No CUDA/HIP kernel text is ported; vLLM/SGLang/oMLX sources are numerics
  references only.
- Community-hinted dense 4B/27B models are UNVERIFIED (research §1); no work
  until weights exist.

## Tickets

| # | Ticket | Type | Priority | Size | Status | Deps |
|---|---|---|---|---|---|---|
| 1 | [TASK-qwen4-vendor-rev-bump.md](../tickets/TASK-qwen4-vendor-rev-bump.md) | TASK | P0 | M | in-progress | none |
| 2 | [TASK-qwen4-registry-worker-fixtures.md](../tickets/TASK-qwen4-registry-worker-fixtures.md) | TASK | P0 | S | done (pre-bump half; post-bump half open) | 1 (pre-bump half runs first) |
| 3 | [FEAT-qwen4-capabilities-advertisement.md](../tickets/FEAT-qwen4-capabilities-advertisement.md) | FEAT | P1 | S | done | 1, 2 |
| 4 | [TASK-qwen4-chat-template-parity.md](../tickets/TASK-qwen4-chat-template-parity.md) | TASK | P1 | S | done | 1 |
| 5 | [BUG-qwen4-mtp-sidecar-classification.md](../tickets/BUG-qwen4-mtp-sidecar-classification.md) | BUG | P1 | S | done | 2 (conditional; may be no-op) |
| 6 | [FEAT-qwen4-ash-skeleton-synthetic-proofs.md](../tickets/FEAT-qwen4-ash-skeleton-synthetic-proofs.md) | FEAT | P1 | L | done | none |
| 7 | [FEAT-qwen4-ash-qsa-sparse-attention.md](../tickets/FEAT-qwen4-ash-qsa-sparse-attention.md) | FEAT | P1 | L | in-progress | 6 |
| 8 | [FEAT-qwen4-ash-moe-shared-sigmoid.md](../tickets/FEAT-qwen4-ash-moe-shared-sigmoid.md) | FEAT | P1 | M | in-progress | 6 |
| 9 | [FEAT-qwen4-ash-ple-ngram-table.md](../tickets/FEAT-qwen4-ash-ple-ngram-table.md) | FEAT | P1 | M | in-progress | 6 |
| 10 | [FEAT-qwen4-ash-moe-cpu-offload.md](../tickets/FEAT-qwen4-ash-moe-cpu-offload.md) | FEAT | P1 | M | in-progress | 8, 9 |
| 11 | [FEAT-qwen4-ash-mtp-draft.md](../tickets/FEAT-qwen4-ash-mtp-draft.md) | FEAT | P2 | M | in-progress | 7, 8 |
| 12 | [TASK-qwen4-successors-watch.md](../tickets/TASK-qwen4-successors-watch.md) | TASK | P3 | S | in-progress | none |
| 13 | [TASK-qwen4-vulkan-perf-baseline.md](../tickets/TASK-qwen4-vulkan-perf-baseline.md) | TASK | P2 | S | proposed | 1 |

## Gates

- Phase 1 gates: `bun scripts/vendor-patches.ts sync` converges;
  `cargo build --locked -p honkbox-server` links; registry + worker unit tests
  green pre/post bump; `/v1/capabilities` fixture test; no performance claim
  without a number from ticket 12.
- Phase 2 gates: synthetic-GGUF e2e mirrors `tests/ash_llm_pipeline.rs`;
  causal/state-isolation tests pass; each kernel matches a CPU golden or
  independent reference numerics (vLLM/SGLang/oMLX cited); memory bounded
  (PLE must not load 20.5B rows eagerly; routed-expert CPU placement must not
  double-count host/device bytes or allocate the full expert set as f32).
- Per-vendor-patch discipline follows `epic-llamacpp-vulkan-perf`: layered
  patches, provenance header + NOTICE entry, KLD gate vs the unpatched build.
- Licensing: Qwen4 weights/code are Apache-2.0, but all weight use remains the
  **operator's responsibility**; honkbox records digest/source only and never
  bundles or downloads weights.
- Verification per ticket, then `bun run ci`.
