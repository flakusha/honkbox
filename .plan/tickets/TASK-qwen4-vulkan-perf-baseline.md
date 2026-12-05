# TASK: Capture Qwen4 Vulkan perf baseline post-bump

Status: proposed
Priority: P2
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: measured llama.cpp-Vulkan timings for a Qwen4-35B-A3B GGUF on the operator hardware (tok/s prefill/decode, at minimum one Q4_K_M-class quant), compared against the qwen35 baseline from the bench harness and ik_llama.cpp's qwen4exp CPU/CUDA numbers as context; the result records whether the ash-native path (tickets 6–10) is worth pursuing beyond correctness.
Verification: bench-harness methodology from `TASK-llm-bench-harness.md` (ceiling, interleaved controls); numbers recorded in this ticket + the dated research note; no claim without a harness number
Links: `.tmp/research/qwen4-support-2026-12-05.md` §3 (Vulkan-specific qwen4 perf reports do not exist yet — UNVERIFIED, 1 day old; ik_llama.cpp fork PRs 2738/2781/2783/2801/2809/2816/2913 per `.tmp/research/ik.md`), §6 item 12; https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF (quant lineup, MTP sidecars, PLE lazy-load `--lazy-mode auto`)
Resources: operator-supplied GGUF (digest/source recorded; no CI downloads); GLSL build-cost discipline per `AGENTS.md`; single selected device, exclusive lease

## Change

- After ticket 1 lands, run the bench harness on a local Qwen4 GGUF (PLE
  lazy-load, optional MTP `draft-mtp` leg measured separately) and record
  ceiling + interleaved-control medians.
- Compare against: qwen35 baseline, the upstream blog's M5 claim (+22% with
  MTP — upstream-reported, single data point), and ik_llama fork CPU/CUDA
  context numbers.
- Write the go/no-go verdict for the ash path into the research note; the
  verdict gates tickets 9–10 priority, not ticket 6–7 correctness work.

## Acceptance criteria

- [ ] Harness-measured Vulkan tok/s for at least one Qwen4 quant recorded with hardware/driver/quant details.
- [ ] MTP on/off delta measured (or recorded unmeasurable with the reason).
- [ ] Go/no-go verdict for ash tickets 9–10 recorded in the dated research note.
- [ ] No upstream claim restated as honkbox-measured.
