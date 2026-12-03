# TASK: Cross-backend Ash vs llama.cpp KLD parity gate

Status: in progress
Priority: P1
Epic: epic-ash-llm-e2e
Owner: finalize-ash-e2e
Acceptance: opt-in ignored test — same GGUF + same prompt, Ash and llama.cpp logits dumps (from `TASK-llm-logits-trait-seam`) compared with `scripts/llm-bench/kld.ts` under a calibrated bound; tolerance calibrated first by llama.cpp-vs-llama.cpp noise (stock vs stock, fixed seeds). Research action A4 — the core e2e gate of the epic.
Verification: `bun run test:ash:llm:parity` (new script, `--include-ignored`, GPU-required, same conventions as `test:parity` / `test:ash:parity` at package.json:53,66)
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2, §3 A4, §4 row 4; `crates/sd-core/tests/parity.rs` (pattern to copy); `scripts/llm-bench/kld.ts` + `kld.test.ts` (floor-fill union softmax, dump-format driven); `TASK-ash-llm-evidence-integration.md` (overlapping acceptance — extend, do not duplicate); `FEAT-ash-qwen35-dense.md`
Resources: GPU opt-in `--include-ignored`; local fixture via `HONKBOX_ASH_QWEN35_MODEL`; lavapipe only for synthetic tests; no CI downloads

## Change

- Add an ignored parity test following the `crates/sd-core/tests/parity.rs` shape: two dumps, `kld.ts` comparison, bound check.
- Calibrate the bound with stock-vs-stock llama.cpp noise on fixed seeds before any Ash number is judged (per `kld.ts` header notes).

## Acceptance criteria

- [ ] Ignored opt-in parity test exists and runs green under the calibrated bound once `FEAT-ash-llm-decode-e2e` lands (harness landed; the Ash leg is blocked on that ticket's Outcome blockers 1–4).
- [x] Calibrated llama.cpp-vs-llama.cpp noise bound is recorded next to the test.
- [x] Extends `TASK-ash-llm-evidence-integration.md` acceptance without duplicating it (same dump format; no second evidence path).

## Outcome

2026-12-03: `scripts/llm-bench/ash-parity.ts` (new, `bun run test:ash:llm:parity`) takes
three `honkbox logits` dumps on the same GGUF + prompt: `llama-cpp` twice for
stock-vs-stock calibration, then `--llm-backend ash`. It reuses `kld.ts`
(`kldGate`, `--max-kld` default `CALIBRATED_KLD_BOUND`, `--min-covered 0.95`) and
fails closed when the measured noise exceeds the bound, when the Ash dump is
structurally incomparable, or when Ash cannot produce a dump at all (the error
names the cause). No harness change beyond backend selection; no download.

Calibration (one RX 7900 XTX, `GGML_VK_VISIBLE_DEVICES=0`, Qwen3.5-9B Q4_K_M,
`kld-prompt.txt`, top-k 20, 16 steps): two `llama-cpp` dumps were byte-identical,
noise KLD 0.000000; the bound stays at the 0.05 harness floor. Re-calibrate after
any llama.cpp pin or KV-type change.

Open: the Ash leg exits 1 with the loader's named error on the real artifact
(no tokenizer bundle / Q6_K / GDN operator / kernels), so no Ash-vs-llama.cpp
KLD number exists yet. Fixture rules: `TASK-ash-llm-fixture-policy.md`.
