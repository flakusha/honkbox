# TASK: Diffusers-tree import decision (support or named refusal)

Status: proposed
Priority: P3
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a dated decision record states either support (split-GGUF grouping + multi-file staging + an external operator-run conversion recipe) or a named refusal (error + docs pointing at the single-file requirement); no implementation ships without an operator tree in hand.
Verification: `bunx markdownlint-cli2` on the decision note; `giwt plan check-links`
Links: `.tmp/research/llamacpp-remaining-surfaces-2026-12-03.md` §1 R10, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G5, `crates/registry/src/lib.rs:419-449`, `TASK-split-gguf-group-merge.md`, `FEAT-sd2-spec.md`
Resources: read-only decision note; no GPU, no model downloads, no tree fixture in CI

## Change

- Decide one of two outcomes and write it down: support, or named refusal.
- Support path, only once an operator tree exists: reuse the split-GGUF grouping from `TASK-split-gguf-group-merge.md`, the multi-file staging from `FEAT-download-provider-adapters.md`, and an external diffusers-to-single-file conversion recipe run by the operator (the `TASK-hf-gguf-converter-recipe.md` pattern).
- Refusal path (the default): sd.cpp loads single-file checkpoints only, so a diffusers tree is refused with a named error naming the single-file requirement, plus docs pointing at the operator-run conversion. Silence is not an option — a tree must never scan as loose unrelated safetensors files.
- No product code, no route, no DTO in this ticket.

## Acceptance criteria

- [ ] The decision note names the outcome, the evidence behind it, and the re-entry condition (an operator tree in hand).
- [ ] If refused: the error is named and documented. If supported: the note links the grouping, staging, and recipe tickets it depends on.
- [ ] No vendored converter, no new dependency, no CI fixture.

[UNKNOWN] Whether any operator will supply a diffusers tree — the decision is written to be revisited only when one does.
