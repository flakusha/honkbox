# TASK: Ash SD numeric-parity harness with tolerance bands

Status: in-progress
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

## Outcome

Written, UNVERIFIED — operator order 2026-12-03: no cargo or bun commands in
this lane, so nothing below was compiled or run. Only `rustfmt --edition
2024` ran on the touched Rust files.

- `crates/ash-backend/tests/ash_numeric_parity.rs` (new,
  `#![cfg(feature = "ash-sd")]`): the real comparison is `#[ignore]` opt-in
  behind the existing `HONKBOX_ASH_PARITY_MODEL` gate (unset = clean skip;
  `HONKBOX_ASH_CLIP_VOCAB_DIR` as before). Both engines run the fixed
  8x8 / one-step fixture: ash on the headless Vulkan device, the reference
  through `SdCppPipeline` as compiled into this test build (the CPU engine —
  the GPU-vs-CPU scope — unless `honkbox-sd-core/vulkan` is unified in).
  Structural checks and same-seed repeatability are reused from
  `ash_parity.rs`, not duplicated.
- Metrics: relative L2, max-abs and MSE over normalized RGB samples plus
  KLD over Laplace-smoothed 256-bin RGB histograms (finite for disjoint
  histograms). No byte equality is asserted.
- Tolerance band: `SD15_GPU_VS_CPP_CPU` at the top of the file — family
  `SD 1.5`, scope ash-GPU vs sd.cpp-CPU, fixture 8x8 / one step — with one
  named bound per metric, UNSET. `check` fails while any bound is unset
  (printing the measured value to set it from) and names the breached bound
  on drift; nothing widens a band automatically.
- Operator timing (stderr, not asserted): total wall time per engine via
  `timed`, plus per-stage spans from the new
  `AshSdPipeline::generate_with_timings` / `StageTimings`
  (`crates/ash-backend/src/sd/stage_timing.rs`): text-encoder, `UNet`
  (weight loads + sampling) and VAE-decode. `SdPipeline::generate` delegates
  to the same body with no sink, output unchanged.
- Shared fixture: `crates/ash-backend/tests/common/sd_parity.rs` (fixed
  prompt/seed request, model gate, structural checks, repeatability);
  `ash_parity.rs` now includes it instead of its private copies.
- Exclusive lease (`common::sd_lease_guard` + the residency `Sd` lease) and
  a per-test output dir (`honkbox-ash-numeric-parity-<pid>`, both PNGs
  written, removed on drop). No bundled weights, no new dependency.
- `bun run test:ash:parity` now runs both harnesses
  (`--test ash_parity --test ash_numeric_parity -- --include-ignored`).
- Synthetic tests (no GPU, no checkpoint; run by
  `cargo test --locked -p honkbox-ash-backend --features ash-sd`):
  `identical_images_are_at_zero_distance`, `pixel_distances_grow_with_drift`,
  `kld_is_finite_and_ordered_by_overlap`, `band_verdict_names_the_breached_bound`,
  `unset_band_never_passes`, plus `clock_writes_only_through_an_attached_sink`
  and `clock_without_sink_is_a_no_op`.

Real bands stay [UNKNOWN]: the first recorded run with a local checkpoint
prints the metrics each bound is set from; until then the opt-in comparison
fails by design ("Unset tolerance fails rather than inventing a pass").

Finalization must run, in order: `cargo test --locked -p honkbox-ash-backend
--features ash-sd`; `cargo clippy --locked -p honkbox-ash-backend --features
ash-sd --all-targets -- -D warnings` (workspace clippy only reaches these
targets when `ash-sd` is in the resolved feature set); `bun run test:ash`;
`bun run test:ash:parity` with and without `HONKBOX_ASH_PARITY_MODEL` (skip
path; the real run is expected to fail UNSET until the band is fixed).

`Status` stays `in-progress` and the boxes stay unticked until those pass.

## Ported (2026-12-09)

Cherry-picked fe2ca0f0 onto port/ash-dequant-budget-parity-2026-12-09
(stacked on the q4k/tokenizer-hygiene branch), commit e2d231a9. Gates:
cargo test -p honkbox-ash-backend --features ash-sd EXIT 0 (lib 392 passed,
ash_numeric_parity 5 passed + 1 ignored opt-in, ash_parity 0 passed + 1
ignored opt-in, no byte equality asserted); clippy ash-sd --all-targets
-D warnings EXIT 0 apart from the two listed pre-existing findings
(device.rs:273, pipeline_cache.rs:171); fmt 0; codegen:check EXIT 0 (87
routes; no DTO change — the source commit adds no capability field, so
api-types untouched); api-types tests 48 passed; docs:check 0; plan
index/check/validate 0 (33 epics / 479 tickets). Port fixes: `mut timings`
binding, `as usize` casts (usize: From<u32> not stable), Band derive drops
Eq (f64), last StageClock borrows timings directly. Real band bounds stay
UNSET by design; bun run test:ash:parity / typecheck for the real run remain
for the finalize lane.
