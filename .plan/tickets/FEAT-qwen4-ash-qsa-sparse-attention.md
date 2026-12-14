# FEAT: Qwen4 QSA indexer + sparse attention pack (ash)

Status: In Progress
**Scope:** QSA indexer + sparse attention pack for the qwen4 family
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the Qwen Sparse Attention indexer (token groups of 4 compressed, ≤512-group top-k selection, gather ≤2048+3 selected tokens) and the sparse-FA consumer over the selected set are proven on Vulkan with a synthetic fixture matching an independent CPU golden; mask/causality tests pass.
Verification: `cargo test --locked -p honkbox-ash-backend`; synthetic fixture CPU golden; causality/mask unit tests; GPU opt-in only via `--include-ignored`
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (`indexer_*` fields, groups of 4, ≤512 groups), §2 (lightning indexer in `qwen4exp`), §4 (kernel references: vLLM https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B, SGLang https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B, oMLX Metal kernels) + §6 item 7
Resources: reference numerics read from vLLM/SGLang model files + oMLX kernels (cite in ticket when landed); no CUDA text ported; synthetic fixtures only

## Change

- Indexer kernels: group-of-4 compression projection, top-k over ≤512 group
  scores, selected-token gather (≤2048 + tail group) building the sparse mask.
- Sparse attention consumer over the gathered set, composing with the
  qwen4 skeleton's QSA slot and qwen35 KV machinery.
- CPU golden fixture per stage (compress → top-k → gather → attend) with
  documented bit-tolerance vs the reference numerics.

## Acceptance criteria

- [ ] Compress/top-k/gather kernels match CPU golden within documented tolerance.
- [ ] Causality: no selected token attends to a future position (mask test).
- [ ] Group-boundary case at exactly 512 groups / 2048 tokens passes.
- [ ] Reference kernel sources cited with revision in this ticket.
