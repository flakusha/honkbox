# FEAT: MTP draft decode for ash qwen4

Status: proposed
Priority: P2
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the single hybrid MTP draft layer (`mtp.rope_theta` 10M) drafts up to the accepted length behind the existing spec-decode policy seam, with acceptance-rate evidence from the synthetic harness; refused loudly (not silently skipped) when the draft sidecar is absent.
Verification: `cargo test --locked -p honkbox-ash-backend`; synthetic draft/verify fixture; `bun run test:server` for the policy seam wiring
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (MTP: 1 hybrid draft layer), §3 (`--spec-type draft-mtp --spec-draft-n-max 3`, +22% tok/s blog claim — single data point), §5 (existing `[llm] spec_decode` plumbing is llama.cpp-side; for ash, MTP drafting is the only spec hook; out of first-pass scope) + §6 item 10
Resources: synthetic fixtures only; depends on QSA + MoE kernels landing first; the +22% claim is upstream-reported, never cited as honkbox-measured

## Change

- Draft head over the qwen4 ash skeleton (hybrid MTP layer), reusing the
  hyper-connection stream state; draft/verify loop behind the existing
  spec-decode policy surface with a named unsupported error when unconfigured.
- Acceptance-rate + tok/s evidence collected from the synthetic harness only;
  any real-model number goes through `TASK-qwen4-vulkan-perf-baseline.md` /
  bench-harness methodology.

## Acceptance criteria

- [ ] Synthetic draft/verify fixture passes; drafts causally consistent.
- [ ] Missing draft sidecar → named refusal, not silent full-model decode.
- [ ] Acceptance-rate evidence recorded from the synthetic harness.
- [ ] No honkbox-measured perf claim without the bench harness.
