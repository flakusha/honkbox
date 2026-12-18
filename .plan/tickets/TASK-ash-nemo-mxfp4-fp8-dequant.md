# TASK: Ash Nemo MXFP4/FP8 dequant + matmul dispatch (P2.5)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash matmul supports MXFP4 (routed experts, PackMxfp4RoutedExperts) and FP8 E4M3 block quant (block 32) for attn projections, via dequant-to-f16 at load or a kernel, with honest memory cost.
Verification: dequant parity tests; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.5; ash matmul support (f32/f16/q8).
Resources: plan §Backend A Quant.

## Change

- Add MXFP4 + FP8 E4M3 block dequant and dispatch in matmul.

## Acceptance criteria

- [ ] Dequant parity vs reference on synthetic tensors.
- [ ] Memory cost documented.

## Non-goals

No real 95B load in CI.

git issue: b46c014
