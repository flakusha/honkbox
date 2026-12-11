# FEAT: Qwen4 routed-expert CPU offload for Ash

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: a configurable suffix of Qwen4 MoE layers executes selected routed experts on CPU from packed host-resident GGUF weights while dense tensors and the shared expert keep their planned device placement; numerics match the Vulkan/CPU proofs and admission charges host and device bytes exactly once.
Verification: `cargo test --locked -p honkbox-ash-backend`; `cargo test --locked -p honkbox-residency`; synthetic mixed-placement decode and offloaded-demand tests
Links: `.tmp/research/ash-moe-engram-cpu-offload-2026-12-11.md`; `FEAT-qwen4-ash-moe-shared-sigmoid.md` (routing/Vulkan baseline); `FEAT-qwen4-ash-ple-ngram-table.md` (shared sparse host-weight reader); `crates/ash-backend/src/llm/moe_expert_dispatch.rs`; `crates/residency/src/memory_demand.rs`
Resources: synthetic small expert tensors only; no checkpoint download, GPU requirement, real-model availability or throughput claim

## Change

- Reuse the sparse host-weight reader from the PLE ticket for checked `u64`
  row/range reads of packed expert matrices into bounded reusable staging;
  never materialize the complete routed-expert set as f32.
- Add an internal `cpu_moe_layers` placement policy equivalent to upstream
  `--n-cpu-moe`: zero preserves the all-device path; N offloads routed experts
  in the last N MoE layers. Dense layers and shared experts are unaffected.
- After top-8 routing, group token rows by unique selected expert, read and
  dequantize only the required gate/up/down matrices, execute the landed
  expert-FFN semantics on CPU, apply the sigmoid output gate and combine.
- Charge packed host weights to RAM, device-resident weights to VRAM, and
  activation/dequantization scratch to its actual owner through
  `MemoryDemand::with_offloaded_bytes`; release staging and leases on every
  error path.

## Acceptance criteria

- [ ] A synthetic mixed dense/MoE decode with `cpu_moe_layers = 0`, one and all MoE layers produces equivalent outputs within the existing documented tolerance.
- [ ] Only unique selected experts are read per layer/batch; repeated selections share staged weights and no whole-model f32 allocation occurs.
- [ ] Packed host bytes and device bytes are conserved with no double count; staging has a stated bound independent of total expert count.
- [ ] Unsupported quantization or an impossible memory budget returns a named error without silently switching backends or partially retaining a lease.
- [ ] No hot-expert LRU, heat profile, persistent cache or dynamic migration is added; those require a later measured GPU-cache ticket.