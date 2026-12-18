# TASK: Ash Nemo MTP head reuse (P2.6)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash reuses the qwen4 MTP path for Nemo's 1-layer MTP (depth 3, MoE shortcut, 3 speculative tokens).
Verification: synthetic MTP proof under ash-llm; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.6; crates/ash-backend/src/llm/qwen4/mtp.rs.
Resources: plan §Backend A MTP.

## Change

- Adapt qwen4 MTP path to Nemo (MoE shortcut).

## Acceptance criteria

- [ ] MTP draft produces 3 speculative tokens on synthetic fixture.

## Non-goals

No perf tuning.

git issue: 104617d
