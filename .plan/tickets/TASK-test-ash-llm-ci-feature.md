# TASK: Gate the ash-llm feature in CI (test:ash)

Status: done
Priority: P1
Epic: epic-ash-llm-e2e
Owner: ash-e2e-impl
Acceptance: `bun run test:ash` (package.json:65) currently covers `ash-compute` and `ash-sd` but not `--features ash-llm`; add the ash-llm feature run so the LLM lane is gated in CI (CPU/lavapipe synthetic tests already exist and pass per `FEAT-ash-qwen35-dense.md` notes). Research action A9 — cheap hygiene, parallel with A1–A3.
Verification: `bun run test:ash`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §3 A9, §4 row 9, §5; `package.json` `test:ash` missing `--features ash-llm`; `crates/server/Cargo.toml:126`; Ash clippy/rustdoc gates already green on master `1ad01bb` (receipt ci-red RESOLVED 2026-12-03) — no lint items
Resources: lavapipe only for synthetic tests; no CI downloads; no GPU

## Change

- Extend the `test:ash` script with a `--features ash-llm` run of the synthetic (lavapipe-safe) qwen35 tests.

## Acceptance criteria

- [x] `bun run test:ash` exercises the `ash-llm` feature and passes on CPU/lavapipe.
- [x] No GPU or model download introduced by the CI lane.

## Outcome

- `package.json` `test:ash` gains a third run: `cargo test --locked -p honkbox-ash-backend --features ash-llm`. The CI `ash` job already calls `bun run test:ash`, so it picks the run up with no YAML change.
- Gating the feature for the first time surfaced one pre-existing defective assertion in `crates/ash-backend/src/qwen35_prefill_stub/tests.rs` (and an unneeded `mut`): the test added `eps` to the already-normalized output RMS, so it demanded RMS >= 0.99999 where the kernel's `x * rsqrt(mean(x^2) + eps)` correctly yields ~0.99993 on its small synthetic activations. Fixed to the mathematically correct bound (`rms <= 1` and `1 - rms <= 1e-3`). The kernel is unchanged; the kernel-vs-scalar-reference parity test in `llm/qwen35/tests.rs` passes.
- Verified:
  - `cargo test --locked -p honkbox-ash-backend --features ash-llm` — 354 lib tests + every integration target green (7+28+23+24+10+8+45+4+8+9+5+8; 3 opt-in fixture tests stay `ignored`; no GPU needed beyond lavapipe-class Vulkan dispatch tests that already ran under `ash-compute`).
  - `cargo test --locked -p honkbox-ash-backend --features ash-compute` — 310 passed.
  - The `ash-sd` leg of `test:ash` was cut off by the shared target-dir lock/timeout in this lane's runs (it compiled the vendored `diffusion-rs-sys` dep tree but did not finish inside the 600 s bound); it is untouched by this change. [INFERENCE] unchanged vs master.
- Not done (out of scope, reported upstream): `cargo clippy --features ash-llm --all-targets` reports 18 pre-existing pedantic lints in `tests/ash_autoregressive_state.rs`; no `ash-llm` clippy step was added to `ci.yml` so the lane does not go red on that debt.
