# FEAT: ash-backend::llm::qwen4 skeleton + synthetic CPU proofs

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: a `qwen4` family module in `crates/ash-backend/src/llm/` composes the 40-layer 3×GDN+1×QSA geometry from config-derived metadata with the first new kernel — 4-stream hyper-connection mixing (`hc_count: 4`, `hc_lowrank: 256`: learned pre-block gates + per-stream scaled adds) — and reuses `qwen35` GDN kernels for the linear layers; synthetic-GGUF e2e mirrors `tests/ash_llm_pipeline.rs` and causal + state-isolation tests pass.
Verification: `cargo test --locked -p honkbox-ash-backend` (feature-gated as qwen35 tests are); synthetic fixtures only; real-weight tests stay opt-in/ignored with digest/license-recorded operator manifests
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (config fields), §2 (qwen3.5/qwen3.8-Flash-Next `qwen4exp` preview deltas), §5 (qwen35 reference `crates/ash-backend/src/llm/qwen35.rs` + `qwen35/{attention,decode,loader}.rs`) + §6 item 6; https://huggingface.co/Qwen/Qwen4-35B-A3B config.json
Resources: deterministic CPU fixtures in a unique `.tmp/ash-qwen4.*` directory; synthetic kv_u32 GGUF harness pattern; geometry from config.json fields (`hc_count`, `hc_lowrank`, `full_attention_interval: 4`, 40 layers, MoE-not-mandatory dense FFN layers); weights remain operator-supplied, digest/source recorded only

## Change

- New `crates/ash-backend/src/llm/qwen4*` module: loader (config fields →
  geometry), block composition — 3×Gated DeltaNet (reuse qwen35 GDN conv +
  head kernels) : 1×QSA placeholder — hyper-connection stream mixing as the
  first proven kernel, per-stream gated residual adds.
- Interleaved partial mrope (rotary pct 0.25, theta 10,000,000,
  `mrope_section` [11,11,10] interleaved) implemented for the text path;
  VL/image mrope deferred to the mmproj path.
- Dense-FFN layers allowed (MoE optional per layer) mirroring PR #33626's
  dense `ffn_gate/up/down` branch.
- Synthetic-GGUF e2e + causal decode/prefill state-isolation tests following
  the qwen35 test layout.

## Acceptance criteria

- [ ] Synthetic-GGUF e2e mirrors `tests/ash_llm_pipeline.rs` for the qwen4 family.
- [ ] Hyper-connection mixing kernel matches an independent CPU reference (golden).
- [ ] Causal + state-isolation tests pass (streams never bleed across requests).
- [ ] Geometry derived from metadata (no hardcoded 40/48 layer assumptions); dense-FFN and MoE layers both compose.
- [ ] Interleaved partial mrope unit test with hand-computed rotation fixture.
