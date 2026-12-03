# TASK: Ash bench/ceiling/soak runs via the llm-bench harness

Status: in progress
Priority: P2
Epic: epic-ash-llm-e2e
Owner: finalize-ash-e2e
Acceptance: `scripts/llm-bench/` ceiling/bench/soak run green against `--llm-backend ash` once `TASK-llm-backend-ash-arm` lands; soak through `/v1/chat` requires cancel + residency-lease correctness on the Ash path first (`LlmPipeline::abort` is a no-op in `AshLlmPipeline` until `FEAT-ash-llm-decode-e2e` wires it). Research action A7.
Verification: harness invocations (`bench:llm`, `bench:llm:ceiling`, `bench:llm:soak`) on the operator GPU against `--llm-backend ash`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2, §3 A7, §4 row 7; `scripts/llm-bench/{ceiling,bench,soak}.ts` (HTTP `/v1/chat` driven, already backend-agnostic); `TASK-llm-bench-harness.md` (the harness itself, done); `FEAT-ash-llm-decode-e2e.md`, `TASK-llm-backend-ash-arm.md`
Resources: operator GPU only (real numbers); local fixture via `HONKBOX_ASH_QWEN35_MODEL`; no CI downloads

## Change

- Run the existing harness unchanged against the Ash backend; fix only Ash-path cancel/lease defects the soak exposes.

## Acceptance criteria

- [ ] Ceiling and bench runs report Ash numbers on the operator GPU.
- [ ] Soak: 100% needle pass, stability within harness gates, cancel/lease correct on the Ash path.
- [ ] No harness changes needed beyond backend selection.

## Outcome

2026-12-03: BLOCKED — not run. `--llm-backend ash` now constructs through
`AshLlmPipeline::load`, but the only local Qwen3.5 GGUF (9B Q4_K_M) is rejected by
the loader (`FEAT-ash-llm-decode-e2e.md` blockers 1–4), so `/v1/chat` cannot
serve an Ash request and ceiling/bench/soak would report only the load error.
Re-run `bun run bench:llm:ceiling`, `bench:llm`, `bench:llm:soak` against
`--llm-backend ash` once that ticket lands; cancel/lease correctness on the Ash
path is implemented (`abort` and per-request cancel both return `Cancelled`) but
unmeasured under soak. Fixture rules: `TASK-ash-llm-fixture-policy.md`.
