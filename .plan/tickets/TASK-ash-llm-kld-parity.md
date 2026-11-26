# TASK: Cross-backend Ash vs llama.cpp KLD parity gate

Status: proposed
Priority: P1
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: opt-in ignored test — same GGUF + same prompt, Ash and llama.cpp logits dumps (from `TASK-llm-logits-trait-seam`) compared with `scripts/llm-bench/kld.ts` under a calibrated bound; tolerance calibrated first by llama.cpp-vs-llama.cpp noise (stock vs stock, fixed seeds). Research action A4 — the core e2e gate of the epic.
Verification: `bun run test:ash:llm:parity` (new script, `--include-ignored`, GPU-required, same conventions as `test:parity` / `test:ash:parity` at package.json:53,66)
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2, §3 A4, §4 row 4; `crates/sd-core/tests/parity.rs` (pattern to copy); `scripts/llm-bench/kld.ts` + `kld.test.ts` (floor-fill union softmax, dump-format driven); `TASK-ash-llm-evidence-integration.md` (overlapping acceptance — extend, do not duplicate); `FEAT-ash-qwen35-dense.md`
Resources: GPU opt-in `--include-ignored`; local fixture via `HONKBOX_ASH_QWEN35_MODEL`; lavapipe only for synthetic tests; no CI downloads

## Change

- Add an ignored parity test following the `crates/sd-core/tests/parity.rs` shape: two dumps, `kld.ts` comparison, bound check.
- Calibrate the bound with stock-vs-stock llama.cpp noise on fixed seeds before any Ash number is judged (per `kld.ts` header notes).

## Acceptance criteria

- [ ] Ignored opt-in parity test exists and runs green under the calibrated bound once `FEAT-ash-llm-decode-e2e` lands.
- [ ] Calibrated llama.cpp-vs-llama.cpp noise bound is recorded next to the test.
- [ ] Extends `TASK-ash-llm-evidence-integration.md` acceptance without duplicating it.
