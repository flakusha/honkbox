# TASK: Ash Nemo GDP mamba2 linear attention block (P2.2)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash gains a GDP (Gated Delta Product) mamba2 linear attention block plus hybrid layer scheduler for the Nemo family (conv_kernel 4, 24 qk/v heads, head dims 128/64, householder 3, mamba2 output gate, residual wide x3), distinct from qwen35 GDN.
Verification: synthetic CPU proof under crates/ash-backend; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.2; crates/ash-backend/src/llm/qwen35* (GDN reference, distinct).
Resources: family spec from plan §Backend A.

## Change

- Implement mamba2 linear attention block and hybrid layer scheduler (pattern "M-M-M*EMEMEM*...-M-").
- Reuse existing conv/scan primitives where possible; record missing ones.

## Acceptance criteria

- [ ] Block decodes synthetic fixture end to end.
- [ ] Causality/state-isolation tests green.

## Non-goals

No real weights, no GPU perf, no vision.

git issue: 287f942
