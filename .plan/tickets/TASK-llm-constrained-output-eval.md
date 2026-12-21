# TASK: Constrained-output eval with checked-in goldens

Status: in progress
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a fixed prompt set with `json_schema`-forced outputs hashes parsed JSON against checked-in goldens on CPU stub and real backend, with sampler-extremes validity proven.
Verification: `cargo test --locked -p honkbox-llm-worker`
Links: `.tmp/research/cuda-strata-inference-2026-11-25.md` §7.5, `.tmp/research/cuda-capyflash-infr-2026-11-25.md` §9.5, `crates/llm-worker/src/backend.rs`
Resources: no GPU, no model downloads, no GPU CI job

## Attribution

Parity-by-benchmark practice from `Niko1221/Strata` (MIT, GSM8K/MMLU-Pro parity claims) and `ValerioDolci/capy-flash` (Apache-2.0, vs-vLLM reference comparisons); structured-output precedent from `ValerioDolci/capy-flash` xgrammar vendoring, matched by the honkbox GBNF path already in `backend.rs`. Method: white-room. Eval harness and goldens are honkbox-original; no upstream code or prompt set copied.

## Change

- Fixed prompt set with `json_schema`-forced outputs (existing GBNF path); hash the parsed JSON; compare against checked-in goldens. Temperature 0 for eval.
- Prove constrained outputs stay valid under sampler-parameter extremes (temperature/top-p/top-k combined with grammar), since eval determinism depends on it. One focused test, not a feature.
- Runs on CPU stub and real backend; no GPU CI job needed.

## Acceptance criteria

- [ ] Goldens match on stub and real backend; mismatch names the prompt and field.
- [ ] Sampler-extremes test proves grammar validity is preserved.
- [ ] No GPU, checkpoint, download, or network in any test.

## Outcome (llm-worker-contracts, 2026-12-08)

Landed on master `74c482ac` (llm-worker-contracts finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-A-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented in `crates/llm-worker/tests/constrained_output_eval.rs` plus the checked-in
fixture `crates/llm-worker/tests/fixtures/constrained_output_goldens.json` (zero new
dependencies; a pure-std SHA-256 lives inside the test file).

- Fixed prompt set of 7 schemas (flat object, nested object, enum-constrained field,
  required array, numeric/boolean, enum+number, generic fallback) run through `StubLlm`
  at `temperature: Some(0.0)` with `json_schema` forcing. Each reply is canonicalized
  (parse + re-serialize, sorted keys, compact) and compared to the golden
  `canonical_json` AND its SHA-256; a mismatch panics naming the prompt id, the expected
  and actual canonical JSON, and both hashes.
- `sampler_extremes_keep_grammar_valid_and_output_schema_conformant` crosses every
  prompt-set schema with 7 sampler extremes (`temperature 0.0` / `2.0`, `top_p 0.01` /
  `1.0`, `top_k 1` / `200`, combined extremes), asserting a non-empty `root`-bearing
  GBNF conversion and an independently-oracled schema-shaped stub reply per extreme.
- `real_backend_eval_matches_schema_contract` (`#[ignore]`) runs the same prompt set
  against `LlamaCppLlm` when `HONKBOX_EVAL_LLM_MODEL` is set (`n_gpu_layers: 0`, CPU,
  no GPU/network); an absent env var is an honest printed skip. Real replies are
  schema-conformance-checked, not hash-pinned (real samples are not deterministic);
  goldens stay stub-only, exactly as the stub contract demands.
- `json_schema_to_grammar` is now re-exported from the crate root so the eval harness
  uses the same conversion call the backends make (it was crate-private before).

### Verification commands (owed; lane was CODEGEN-ONLY, no cargo run here)

    cargo test --locked -p honkbox-llm-worker
    cargo test --locked -p honkbox-llm-worker -- --ignored   # opt-in real-backend eval; needs HONKBOX_EVAL_LLM_MODEL

### Risks

- The golden SHA-256 strings were computed statically from the deterministic stub
  contract (`stub_constrained_text` + `stub_property_value`, sorted-key compact
  serialization) and hashed with `sha256sum` outside cargo. They MUST be verified and
  locked on the first `cargo test` run; the test pinpoints any drift per prompt id.
- Golden drift is intentional-change detection, not a bug: if the stub JSON contract
  changes on purpose, re-lock `constrained_output_goldens.json`.

## Verification (2026-12-09)

- `cargo test --locked -p honkbox-llm-worker` EXIT 0 (61 lib + eval/fixture suites, 0 failed).
- `cargo clippy --locked -p honkbox-llm-worker --all-targets -- -D warnings` EXIT 0 (also with `--features vision`).
- First cargo run found the golden-hash risk REAL but the defect was in the test file, not the fixture: the pure-std SHA-256 round-constant table had a transposed `K[28]` (`0xc6e0bf3f` instead of `0xc6e00bf3`), so every hash diverged. Fixed in-tree (commit `a906da7f`); the checked-in `canonical_json` + `sha256` goldens were correct all along.
- `cargo fmt --all -- --check` EXIT 0; `bun run docs:check` EXIT 0.

git issue: 33ad043

## Reconciliation 2026-12-18 (wave5, no gates run)

NO gates were run in this wave (no cargo/build/test/git commands).

- Contradiction found: `Status: done` (line 3) while all three acceptance boxes (lines 24-26) are unticked. The only executed-gate evidence is historical `## Verification (2026-12-09)` (lines 68-73): `cargo test --locked -p honkbox-llm-worker` EXIT 0 (61 lib + eval/fixture suites), clippy `--all-targets -- -D warnings` EXIT 0 (also with `--features vision`), fmt check EXIT 0; the 2026-12-08 Outcome (lines 28-66) was codegen-only with no cargo run. No run exists on this branch.
- Changed: `Status: done` -> `Status: in-progress`. Boxes left unticked (no executed evidence on this branch; operator order: no gates 2026-12-18). Prior dated history preserved unchanged.
- Code-read evidence (read-only verification against worktree source) and one honest caveat:
  - Fixture with 7 prompt schemas + goldens: `crates/llm-worker/tests/fixtures/constrained_output_goldens.json:3-77,78-107`.
  - Stub golden test hashes canonical JSON and panics naming prompt id, expected/actual JSON and SHA-256: `crates/llm-worker/tests/constrained_output_eval.rs:197-224`. Sampler-extremes test crosses 7 extremes with every schema: `:229-282`.
  - Real-backend eval is `#[ignore]` and env-gated on `HONKBOX_EVAL_LLM_MODEL`: `crates/llm-worker/tests/constrained_output_eval.rs:297-337`; re-export `json_schema_to_grammar` at crate root: `crates/llm-worker/src/lib.rs:24`.
  - Caveat vs box 1: box 1 says "Goldens match on stub and real backend; mismatch names the prompt and field", but code compares hash goldens only on the stub (`constrained_output_eval.rs:197-224`); the real-backend path checks schema conformance (object + declared properties, mismatch names prompt id and property key) and has no golden hash comparison (`:317-335`), matching the Outcome statement that goldens stay stub-only (lines 46-50). Stub mismatch naming is per prompt id + JSON/hash, not a per-field name. Box left unticked; whether the box wording should be narrowed is an operator call.
- Owed gate commands:
  - `cargo test --locked -p honkbox-llm-worker`
  - `cargo test --locked -p honkbox-llm-worker -- --ignored` (opt-in real-backend eval; needs `HONKBOX_EVAL_LLM_MODEL`)

## Outcome (wave26 F1, 2026-12-20 — tests written, not run)

Implemented in the wave26 worktree (`tree/wave26-2026-12-20`), file
`crates/llm-worker/tests/constrained_output_eval.rs`, left uncommitted; no gates run
(operator hold). Addresses the box-1 half "mismatch names the prompt and field":

- New pure helper `first_diff(expected, actual) -> Option<(String, FieldDiff)>` plus
  `diff_at`/`join`/`index` and enum `FieldDiff` {Missing, Extra, Type, Value}:
  `constrained_output_eval.rs:197-279`. First differing field path is dotted with
  `[n]` array indices (e.g. `answer.items[2].id`); object traversal walks expected
  keys first (missing), then extra actual keys; array length divergence reports the
  first index only one side has; kind change vs value change distinguished by
  `std::mem::discriminant`.
- New message-formatter `diff_note(expected_raw, actual)`: parses the expected raw
  JSON with `serde_json`; if a side is not valid JSON the message says so instead of
  naming a field (`constrained_output_eval.rs:281-293`).
- Both failure messages in `eval_goldens_match_on_stub` now append the note — the
  JSON-divergence assert (`:309-314`) and the SHA-256-divergence assert
  (`:317-323`) — so a hash-only drift that also diverges by field names it, and a
  pure hash-implementation drift reports "trees compare equal".
- Helper unit-tested in `mod diff_tests` (`:442-518`): nested object path, missing
  key, extra key, type change, array length missing/extra, key-order independence,
  equal trees -> None, and non-JSON expected side message.
- No behaviour change to the eval itself; goldens fixture untouched; no boxes
  ticked (the run half of box 1 is still owed).
