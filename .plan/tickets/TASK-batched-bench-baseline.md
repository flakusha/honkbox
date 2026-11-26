# TASK: Batched-bench baselines before batching-policy decisions

Status: proposed
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: Published `batched-bench` JSONL baselines (shared and split prompt modes) for the reference VRAM class exist in research, with N_KV/T_PP/S_PP/T_TG/S_TG columns; no batching-policy code changes in this ticket.
Verification: operator rerun command recorded in the research note; `bunx markdownlint-cli2` on touched docs
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W17–W18, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/batched-bench/README.md:27-60`, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/fit-params/README.md`
Resources: operator GPU machine; model + corpus paths operator-local; results committed as a research note only

## Change

- Run the vendored `batched-bench` in both modes (`prompt shared` and `prompt not shared`) across a PP/TG/B grid at the reference VRAM class; store JSONL (`--output-format jsonl`) plus the exact command lines in a dated `.tmp/research/` note.
- Record `llama-bench --list-devices` output, `n_gpu_layers`, thread settings, and `fit-params` memory-breakdown output alongside, so the ledger's KV estimates (`kv_cache_bytes`, `clamp_n_ctx`, `vram_budget_bytes`) can later be calibrated against them (calibration itself is a follow-up, not this ticket).
- Mirror the `llama-bench` flag vocabulary (repetitions, formats md/csv/json/jsonl/sql, `-pg` ranges) in the note so later `honkbox bench` work stays comparable.

## Acceptance criteria

- [ ] Research note holds the full command lines, device output, and JSONL rows; a second operator can reproduce the table.
- [ ] No policy, queue, or cohort code touched; cohort-batching tickets cite these numbers as their input.
- [ ] No CI gate, no model download in-repo, no new dependency.

[UNKNOWN] Reference VRAM class and grid density; set by whoever runs the baseline.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.
