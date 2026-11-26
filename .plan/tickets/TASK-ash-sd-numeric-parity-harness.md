# TASK: Ash SD numeric-parity harness with tolerance bands

Status: proposed
Priority: P1
Epic: epic-sd-native-backend
Owner: unassigned
Acceptance: New env-gated test compares ash SD output against sd.cpp on a tiny fixed fixture (8x8, 1 step) with declared MSE/KLD tolerance bands; structural and same-seed repeatability checks retained; no byte equality asserted.
Verification: `bun run test:ash:parity`, `cargo test --locked -p honkbox-ash-backend --features ash-sd`
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W22–W23, `crates/ash-backend/tests/ash_parity.rs`, `crates/sd-core/tests/parity.rs`
Resources: `HONKBOX_ASH_PARITY_MODEL` + `HONKBOX_ASH_CLIP_VOCAB_DIR` (existing gate); private tmp output dir; exclusive single-device lease

## Change

- Add `crates/ash-backend/tests/ash_numeric_parity.rs` (`#![cfg(feature = "ash-sd")]`, `#[ignore]` opt-in like `ash_parity.rs`): fixed prompt/seed fixture, 8x8 single-step generation on ash and sd.cpp, MSE plus KLD between outputs, tolerance constants declared at the top of the file.
- Keep structural checks (PNG magic, dimensions, alpha) and same-seed repeatability from `ash_parity.rs` by reuse, not duplication.
- Operator timing via `eprintln!` (not asserted): total wall time plus per-stage spans for text-encoder, UNet, and VAE-decode.
- Unset tolerance fails rather than inventing a pass; GPU-vs-CPU bands stay family-scoped per the `FEAT-ash-qwen35-dense` precedent (relative L2 / max-abs form).

## Acceptance criteria

- [ ] Test skips cleanly without `HONKBOX_ASH_PARITY_MODEL`; runs with `--include-ignored` when set.
- [ ] Tolerance constants named per family/scope; a deliberately loosened band is the only way the test passes on drift.
- [ ] No bundled weights, no new dependency, no shared GPU state; per-test tmp dir with deterministic cleanup.

[UNKNOWN] Real-checkpoint tolerance values until fixed against the pinned reference; synthetic-first, real bands set at implementation start.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.
