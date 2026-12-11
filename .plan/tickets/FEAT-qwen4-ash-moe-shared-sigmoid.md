# FEAT: MoE 256 routed / 8 active + shared expert with sigmoid gate (ash)

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: Qwen4 MoE routing (256 experts, top-8 per token, 1 shared expert, sigmoid output gate) composes on Vulkan and decode matches the CPU proof; expert packing respects the VRAM/residency ledger (bounded by `MemoryDemand`, no unbounded expert residency).
Verification: `cargo test --locked -p honkbox-ash-backend`; CPU golden decode proof; residency demand test
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (`num_experts_per_tok: 8`, `shared_expert_intermediate_size: 512`, `moe_intermediate_size: 512`, sigmoid output gate), §2 (`moe_intermediate_size` + sigmoid gate new vs qwen3.5) + §6 item 8; existing routing reference `crates/ash-backend/src/moe_route*` + landed MoE primitives (epic-ash-native-families A4); dependent host placement `FEAT-qwen4-ash-moe-cpu-offload.md`
Resources: synthetic expert tensors only; VRAM ledger friendly per `crates/residency`; weights operator-supplied

## Change

- Routing kernel (top-8 over 256 experts) reusing the landed MoE dispatch
  primitives; add the sigmoid output gate (qwen3.5 uses a different gate —
  verify and differ explicitly).
- Shared-expert path composed alongside routed experts; expert weight packing
  sized through the residency MemoryDemand estimator.
- Dense/mixed layer schedules (MoE-not-mandatory per layer) honored from the
  qwen4 skeleton geometry.

## Acceptance criteria

- [ ] Decode matches the CPU proof within documented tolerance.
- [ ] Sigmoid gate verified against hand-computed fixture (differs from qwen3.5 gating).
- [ ] Expert residency bounded; demand estimator reflects packed experts.
- [ ] Mixed dense/MoE layer schedules compose in the e2e fixture.
