# TASK: Ash Nemo 1M context KV management (P2.7)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash manages Nemo's 1M context KV cache via reuse of qwen4 lazy offload (host sparse / CPU offload), with honest capability gating for consumer hardware.
Verification: synthetic KV offload test; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.7; qwen4 lazy offload; llm-worker kv_spill (not in ash).
Resources: plan §Backend A Context.

## Change

- Reuse qwen4 lazy offload for Nemo KV; document host memory requirements.

## Acceptance criteria

- [ ] Offload path exercised on synthetic fixture.
- [ ] Hardware-fit gating documented.

## Non-goals

No real 1M run in CI.

git issue: 0713e5f
