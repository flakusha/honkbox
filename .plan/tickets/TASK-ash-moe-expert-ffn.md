# TASK: Ash two-expert top-1 MoE expert-FFN proof

Status: done
Status evidence: isolated rustc harness, 5 passed / 0 failed on 2026-11-30; see `.tmp/intercom/LANE-N8-moe-expert-2026-11-30.md` Outcome.
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: a disconnected host-f32 module paired with the landed top-k router: finite gate-score validation, two-expert top-1 SwiGLU expert FFN, weighted combine, optional shared-expert channel, per-expert capacity/drop accounting, named count-mismatch/empty/non-finite refusals and no cross-request state. No product wiring, checkpoint or device work.
Verification: `timeout 120s rustfmt --edition 2024 --check crates/ash-backend/src/moe_expert_stub.rs` (exit 0); `timeout 120s rustc --edition=2024 --test .tmp/n8-moe-expert-harness.rs -o /tmp/n8-moe-expert-tests && timeout 120s /tmp/n8-moe-expert-tests` (exit 0, 5 passed / 0 failed). The scratch harness mirrors only `VkError::Device(String)` and includes the module via `#[path = "../crates/ash-backend/src/moe_expert_stub.rs"]`.
Links: `.tmp/research/ash-network-support-coverage-2026-11-30.md:132`; `crates/ash-backend/src/moe_route_stub.rs`; `crates/ash-backend/src/decoder_ops.rs`; `crates/ash-backend/src/moe_expert_stub.rs`.

## Verified gap

- **[FACT]** `.tmp/research/ash-network-support-coverage-2026-11-30.md:132` lists "MoE top-k routing + expert FFN" as missing everywhere and names a two-expert top-1 CPU fixture with finite gates and no cross-request state as the smallest honest proof.
- **[FACT]** `moe_route_stub.rs` (MC-20) landed separately and computes routing only; it explicitly performs no expert computation. This ticket covers the complementary expert-FFN/combine proof and leaves the router file unmodified.
- **[FACT]** `decoder_ops.rs` supplies the `silu(gate) * up` arithmetic and `VkError::Device(String)` validation shape reused here; no new dependency or generated edit.
- **[FACT]** The module is intentionally disconnected: no `mod`, route, DTO, dependency or generated-file edit, so a workspace build/test is not a meaningful gate for it.

## Non-goals

Real checkpoints, GGUF weight loading, Vulkan/GPU dispatch, batched token pipelines, family wiring, new dependencies, performance or quality claims.