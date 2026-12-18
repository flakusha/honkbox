# TASK: Ash Nemo MoE router (mistral) (P2.3)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash MoE router for Nemo: 512 routed experts top-10 + 1 shared, latent expert (768 latent + rms norm), shortcut MoE (pos1), normalized sigmoid, routed_scale 3.16, load-bias, distinct from qwen3_next/inkling2 routers.
Verification: synthetic routing proof under ash-llm; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.3; crates/ash-backend/src/moe_route_stub.
Resources: plan §Backend A MoE.

## Change

- Implement mistral router + latent expert + shared/shortcut MoE.
- Reuse moe_route_stub patterns.

## Acceptance criteria

- [ ] Router selects top-10 + shared on synthetic fixture.
- [ ] Normalized sigmoid + routed_scale applied.

## Non-goals

No real weights, no perf.

git issue: eeba564
