# TASK: Vision-ingest tested contract (fixture + mmproj-less refusal)

Status: in progress
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a fixture test proves image + mmproj + question through `LlamaCppLlm` where vision is compiled, and a mmproj-less model refusal names the reason.
Verification: `cargo test --locked -p honkbox-llm-worker`
Links: `.tmp/research/cuda-strata-inference-2026-11-25.md` §7.3, `TASK-llm-vision-default.md`, `crates/llm-worker/src/lib.rs`, `crates/llm-worker/src/backend.rs`
Resources: tiny image fixture; no GPU, no model downloads

## Attribution

Requirement pattern from `Niko1221/Strata` (MIT), which ships optional image input on its localhost API with an explicit unsupported-model refusal. Method: white-room. No upstream code involved; the seam (`ChatMessage.images`, mmproj marker splice, `LlmError::Vision`) already exists in honkbox.

## Change

- Add a fixture test: tiny image + mmproj + canned question through `LlamaCppLlm` where the `vision` feature is compiled.
- Promote the mmproj-less 501-with-reason to a tested contract: text-only model plus image attachment fails with the reason named, never silent text.
- No new seam, no route change, no fetch behavior change (data-URI-only contract unchanged).

## Acceptance criteria

- [ ] Fixture test passes where `vision` is compiled and skips honestly where it is not. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); the recorded 2026-12-09 EXIT 0 runs are not a run on this branch. Read-verified evidence: `crates/llm-worker/tests/vision_ingest_contract.rs:97` `vision_feature_compiled_gate_accepts_declared_support` `#[cfg(feature = "vision")]`, :83 `feature_disabled_build_refuses_images_honestly`.)
- [ ] mmproj-less refusal names the model limitation; no vision inference is faked by the stub beyond its existing emulation. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); the recorded 2026-12-09 green runs are not a run on this branch. Read-verified evidence: `llm_worker::validate_vision_input` + `VISION_REFUSAL` at `crates/llm-worker/src/lib.rs:604-621`; test `mmproj_less_refusal_names_model_limitation` at `tests/vision_ingest_contract.rs:58`.)
- [ ] No GPU, checkpoint, download, or network fetch in any test. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18). Read-verified evidence: tests use an embedded 70-byte PNG (`tests/vision_ingest_contract.rs:39`); the real-weights fixture is `#[ignore]` + env-gated (:136-137) and needs no network.)

## Outcome (llm-worker-contracts, 2026-12-08)

Landed on master `74c482ac` (llm-worker-contracts finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-A-2026-12-10.md`). Status swept done 2026-12-10 (R5) [historical; superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`].

Implemented in `crates/llm-worker/tests/vision_ingest_contract.rs` with a tiny embedded
70-byte valid 1x1 transparent PNG (no binary fixture file, no download).

- New shared fail-closed gate `llm_worker::validate_vision_input(supports_vision, req)`
  plus `VISION_REFUSAL` (lib.rs): any message carrying image attachments on a pipeline
  without a multimodal projector is an explicit `LlmError::Vision` naming the mmproj /
  text-only limitation (and the compiled-out `vision` feature on non-`vision` builds).
  `LlamaCppLlm::run` now calls it BEFORE any context/eval work (fail fast), and both
  `eval_images` variants reuse it, so the refusal message is one convention everywhere.
- `mmproj_less_refusal_names_model_limitation`: proves the gate refuses with
  `LlmError::Vision`, Display naming `mmproj` and `text-only`; stays a no-op for a
  vision-capable pipeline and for image-free requests. The stub keeps its documented
  emulation (accepted, canned text) — no vision inference is faked beyond that.
- `feature_disabled_build_refuses_images_honestly` (`#[cfg(not(feature = "vision"))]`)
  asserts the feature-off build refuses honestly; `vision_feature_compiled_gate_
  accepts_declared_support` (`#[cfg(feature = "vision")]`) is the feature-on assertion.
- `load_refuses_missing_mmproj_naming_the_projector`: pre-weight guard (no GPU, no
  weights, no backend init) — a configured-but-missing mmproj fails at `load` naming
  the projector file.
- `vision_ingest_real_weights_fixture` (`#[cfg(feature = "vision")]`, `#[ignore]`):
  tiny PNG + canned question through a real `LlamaCppLlm` (`n_gpu_layers: 0`, CPU).
  With `HONKBOX_EVAL_LLM_MMPROJ` set the full projector ingest/splice/eval path runs;
  without it the REAL text-only `Vision` refusal is asserted against real weights.
  Absent `HONKBOX_EVAL_LLM_MODEL` = honest printed skip.

### Verification commands (owed; lane was CODEGEN-ONLY, no cargo run here)

    cargo test --locked -p honkbox-llm-worker
    cargo test --locked -p honkbox-llm-worker --features vision   # feature-on cfg tests
    cargo test --locked -p honkbox-llm-worker --features vision -- --ignored   # real-weights fixture; needs HONKBOX_EVAL_LLM_MODEL

### Risks

- The `#[cfg(feature = "vision")]` tests are compiled only under `--features vision`;
  the default-feature gate run (`cargo test --locked -p honkbox-llm-worker`) exercises
  the refusal + missing-mmproj guards but not the vision-compiled cfg arm.
- No cargo gate was run in this lane (box busy); fmt/dprint/git-diff-check are clean
  and the code paths reuse the existing refusal seam, but first `cargo test` should
  confirm compile + assertions.

## Verification (2026-12-09)

- `cargo test --locked -p honkbox-llm-worker` EXIT 0 and `cargo test --locked -p honkbox-llm-worker --features vision` EXIT 0 (61 lib passed; vision build adds the 2 eval + 4 vision tests, env-gated real-model tests remain ignored without `HONKBOX_EVAL_LLM_MODEL`).
- Repairs needed: non-`vision` `eval_images` returned `Result<(), _>` where the tuple type is required (now gates then fails closed with `VISION_REFUSAL`), and the test was missing the `LlmPipeline` trait import; both in commit `a906da7f`.
- `cargo clippy -D warnings` EXIT 0 both with and without `--features vision`; `cargo fmt --all -- --check` EXIT 0.

git issue: 9924d87

2026-12-18 revert (no gates run): all acceptance boxes unticked — the recorded 2026-12-09 green runs are not a run on this branch, so every tick needs a fresh run here; owed: `cargo test --locked -p honkbox-llm-worker` and `cargo test --locked -p honkbox-llm-worker --features vision`. The acceptance code and named tests exist on branch `fix/verify-grid-replay-2026-12-18` — `validate_vision_input` (`crates/llm-worker/src/lib.rs:617`), `VISION_REFUSAL` (:604), and tests `tiny_png_fixture_is_well_formed` (:39), `mmproj_less_refusal_names_model_limitation` (:58), `feature_disabled_build_refuses_images_honestly` (:83), `vision_feature_compiled_gate_accepts_declared_support` (:97), `load_refuses_missing_mmproj_naming_the_projector` (:109), ignored `vision_ingest_real_weights_fixture` (:137). Status stays `done` on the recorded 2026-12-09 gate runs [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`; the recorded 2026-12-09 runs are historical, not a run on this branch]; no new claims beyond those.

**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`, not closed]

## Reconciliation 2026-12-18 (wave5, no gates run)

NO gates were run in this wave (no cargo/build/test/git commands).

- Contradiction found: `Status: Done` (line 3) while all three acceptance boxes (lines 24-26) are unticked, and the 2026-12-18 revert note (line 80) disagreed with itself: it says ticks were reverted for lack of a run on this branch, yet its last sentence still said `Status stays done` on the recorded 2026-12-09 gate runs. Recorded 2026-12-09 evidence (lines 74-76): `cargo test --locked -p honkbox-llm-worker` EXIT 0 and `--features vision` EXIT 0 (61 lib passed; vision build adds 2 eval + 4 vision tests), clippy `-D warnings` EXIT 0 both feature sets, fmt check EXIT 0. That is historical, not a run on this branch.
- Changed: `Status: Done` -> `Status: in-progress`. Boxes left unticked (no executed run on this branch; operator order: no gates 2026-12-18). Prior dated history (`Outcome` 2026-12-08, `Verification` 2026-12-09, revert note) preserved unchanged.
- Code-read evidence (read-only verification against worktree source):
  - `VISION_REFUSAL`: `crates/llm-worker/src/lib.rs:604`; fail-closed `validate_vision_input`: `crates/llm-worker/src/lib.rs:617-621`.
  - Tests in `crates/llm-worker/tests/vision_ingest_contract.rs`: `tiny_png_fixture_is_well_formed` :39, `mmproj_less_refusal_names_model_limitation` :58, `feature_disabled_build_refuses_images_honestly` :83 (feature-off cfg at :81), `vision_feature_compiled_gate_accepts_declared_support` :97 (`#[cfg(feature = "vision")]` at :95), `load_refuses_missing_mmproj_naming_the_projector` :109, ignored env-gated `vision_ingest_real_weights_fixture` :137 (`#[ignore]` :136, cfg at :134). No network/GPU/model download in the non-ignored tests.
- Exact owed gate commands:
  - `cargo test --locked -p honkbox-llm-worker`
  - `cargo test --locked -p honkbox-llm-worker --features vision`
  - `cargo test --locked -p honkbox-llm-worker --features vision -- --ignored` (real-weights fixture; needs `HONKBOX_EVAL_LLM_MODEL`)

## Reconciliation 2026-12-18 (wave7, no gates run)

NO gates, builds, tests, cargo/bun runs, or git commands were run for this edit.

- Contradiction fixed: line 30 (`Outcome` block) read "Status swept done 2026-12-10 (R5)." while `Status:` is `in-progress`. Amended in place: "Status swept done 2026-12-10 (R5) [historical; superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`]."
- Contradiction fixed: line 80 (2026-12-18 revert note) ended with "Status stays `done` on the recorded 2026-12-09 gate runs; no new claims beyond those." while `Status:` is `in-progress`. Amended in place: old -> new "Status stays `done` on the recorded 2026-12-09 gate runs [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`; the recorded 2026-12-09 runs are historical, not a run on this branch]; no new claims beyond those."
- Contradiction fixed: line 82 read "**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown" while `Status:` is `in-progress`. Old -> new: "**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`, not closed]".
- `Status: in-progress` and all three acceptance boxes are unchanged (none ticked). No gate command text, gate count, or recorded result was altered; prior dated history (`Outcome` 2026-12-08, `Verification` 2026-12-09, revert note) and the wave5 reconciliation block are preserved.
- Owed gates (NOT run):
  - `cargo test --locked -p honkbox-llm-worker`
  - `cargo test --locked -p honkbox-llm-worker --features vision`
  - `cargo test --locked -p honkbox-llm-worker --features vision -- --ignored` (real-weights fixture; needs `HONKBOX_EVAL_LLM_MODEL`)
