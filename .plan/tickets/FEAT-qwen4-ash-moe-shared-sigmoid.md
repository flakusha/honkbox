# FEAT: MoE 256 routed / 8 active + shared expert with sigmoid gate (ash)

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: Qwen4 MoE routing (256 experts, top-8 per token, 1 shared expert, sigmoid output gate) matches the CPU proof and the hand-computed gate fixture; expert packing respects the VRAM/residency ledger (bounded by `MemoryDemand`, no unbounded expert residency); mixed dense/MoE schedules compose in the e2e fixture. Vulkan composition stays unproven in this lane (no-GPU directive).
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` (29 unit + 6 e2e pass, 1 real-weight test ignored); CPU golden decode proof; residency demand test; scoped clippy `-D warnings` clean.
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (`num_experts_per_tok: 8`, `shared_expert_intermediate_size: 512`, `moe_intermediate_size: 512`, sigmoid output gate), §2 (`moe_intermediate_size` + sigmoid gate new vs qwen3.5) + §6 item 8; existing routing reference `crates/ash-backend/src/moe_route*` + landed MoE primitives (epic-ash-native-families A4); dependent host placement `FEAT-qwen4-ash-moe-cpu-offload.md`
Resources: synthetic expert tensors only; VRAM ledger friendly per `crates/residency`; weights operator-supplied

## Change

- Routing kernel (top-8 over 256 experts) reuses the landed router contract
  (`route_inkling2`: sigmoid scores normalized over the selection, from
  `moe_route_stub`); Qwen3.5 MoE gates with softmax (`route_qwen3_next`) and is
  deliberately not copied.
- Shared-expert path composed alongside routed experts; expert weight packing
  sized through the residency `MemoryDemand` estimator
  (`Qwen4MoeWeights::memory_demand`).
- Dense/mixed layer schedules (MoE-not-mandatory per layer) honored per block
  from the GGUF tensor set (`ffn_gate_inp` presence), not a hardcoded schedule.

## Acceptance criteria

- [x] Decode matches the CPU proof within documented tolerance
  (`qwen4_prefill_and_chunk_decode_agree`, `qwen4_pipeline_prefill_decode_agree_and_are_deterministic`).
- [x] Sigmoid gate verified against hand-computed fixture, differs from qwen3.5 gating
  (`qwen4_moe_sigmoid_gate_matches_hand_computed_fixture`; sigmoid and softmax weights differ by > 1e-3).
- [x] Expert residency bounded; demand estimator reflects packed experts
  (`qwen4_moe_memory_demand_is_bounded_by_resident_experts`: router + shared + top-8 slots, never all 256).
- [x] Mixed dense/MoE layer schedules compose in the e2e fixture
  (`qwen4_pipeline_dense_and_moe_layers_compose`, `qwen4_dense_and_moe_layers_compose`).
- [ ] Composes on Vulkan (GPU-gated: needs a Vulkan device test kept `#[ignore]`d in this lane).

Deferred 2026-12-19: the only open box is the Vulkan composition test, explicitly GPU-gated and kept #[ignore]d (hardware); CPU composition is verified 2026-12-15.

## Notes

- Top-8 of 256 proven (`qwen4_moe_routes_top8_of_256_experts`): selection is
  descending sigmoid score with lower-id ties, weights sum to one.
- `moe_expert_dispatch` is not reused for the expert loop: its `ExpertWeights`
  takes split `gate`/`up` borrows while the Qwen4 loader packs fused `gate_up`
  rows, so reuse would force a copy; the router contract is the shared primitive.
- Verified against the vendored reference (llama.cpp 1c2adc75f): `qwen35moe.cpp`
  routes with `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`; `qwen4exp.cpp` also uses
  SOFTMAX in the preview graph while the Qwen4 config and this ticket specify a
  sigmoid output gate. The implementation follows the ticket/config spec; the
  routed-gate activation stays the one open question for real-weight validation.
- The shared-expert sigmoid gate tensor (`ffn_gate_inp_shexp`) is not read: the
  shared expert is always-on as specified; add the gate when weights confirm it.

## Landed

- `crates/ash-backend/src/llm/qwen4.rs`: MoE combine routes through
  `route_inkling2`, shared expert runs alongside, `Qwen4MoeWeights::memory_demand`
  returns the resident packing estimate (`DemandSource::Estimated`).
- `crates/ash-backend/src/llm/qwen4/tests.rs`: three new tests (hand-computed
  sigmoid fixture vs Qwen3.5 softmax, top-8 of 256, bounded residency demand).
- Loader/e2e changes: none needed; dense-vs-MoE is already per-layer from the
  GGUF tensor set and the mixed e2e fixture already covers it.

## Verified (2026-12-15, lane qwen4-qsa-fin-15)

- `cargo fmt --all -- --check` → EXIT 0.
- `cargo check --locked -p honkbox-ash-backend --features ash-llm` → EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` → EXIT 0:
  46 lib tests passed / 0 failed (including the hand-computed sigmoid gate, top-8 of
  256 and bounded-residency tests); `ash_qwen4_pipeline` 6 passed / 0 failed / 1 ignored.
- Rebased onto master `4ad36e9d` (5 behind, clean rebase); gates rerun on the rebased tip.
- The Vulkan composition box stays unchecked: no GPU in this lane (no-GPU directive);
  CPU composition is proven by the mixed dense/MoE e2e tests.
