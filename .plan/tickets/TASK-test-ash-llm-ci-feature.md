# TASK: Gate the ash-llm feature in CI (test:ash)

Status: proposed
Priority: P1
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: `bun run test:ash` (package.json:65) currently covers `ash-compute` and `ash-sd` but not `--features ash-llm`; add the ash-llm feature run so the LLM lane is gated in CI (CPU/lavapipe synthetic tests already exist and pass per `FEAT-ash-qwen35-dense.md` notes). Research action A9 — cheap hygiene, parallel with A1–A3.
Verification: `bun run test:ash`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §3 A9, §4 row 9, §5; `package.json` `test:ash` missing `--features ash-llm`; `crates/server/Cargo.toml:126`; Ash clippy/rustdoc gates already green on master `1ad01bb` (receipt ci-red RESOLVED 2026-12-03) — no lint items
Resources: lavapipe only for synthetic tests; no CI downloads; no GPU

## Change

- Extend the `test:ash` script with a `--features ash-llm` run of the synthetic (lavapipe-safe) qwen35 tests.

## Acceptance criteria

- [ ] `bun run test:ash` exercises the `ash-llm` feature and passes on CPU/lavapipe.
- [ ] No GPU or model download introduced by the CI lane.
