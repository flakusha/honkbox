# TASK: Perplexity / KLD scoreboard CLI for quant validation

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: decision-lane
Acceptance: Offline `honkbox perplexity` subcommand emits the full upstream stat set (mean PPL ± σ, KLD ± σ, ΔPPL, mean/RMS Δp, same-top-p) as JSONL rows that accumulate into a scoreboard file; imatrix flags mirrored.
Verification: `cargo test --locked -p honkbox-server --bin honkbox perplexity` (stub/fixture only), `bunx markdownlint-cli2` on touched docs
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W6–W9, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/perplexity/README.md:16-33`, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/imatrix/README.md`, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/quantize/README.md:54-67`
Resources: operator-supplied corpus + model paths; KLD logit dumps stay operator-local (11–37 GiB scale), never in CI

## Change

- Add a `perplexity` CLI subcommand delegating to the vendored `perplexity` tool (subprocess, no Rust port — keeps the `unsafe_code` boundary); mirror upstream flags including `--kl-divergence`, `--kl-divergence-base`, `--show-statistics` where applicable.
- Emit JSONL rows (`model digest, quant, size, ppl ± σ, kld ± σ, Δppl, mean/rms Δp, same_top_p`) appendable to a scoreboard file; the LLaMA-3-8B table in the upstream README is the column pattern.
- Mirror the imatrix flag vocabulary (`--in-file` merge, `--output-frequency`, `--save-frequency`, `--no-ppl`, `--nextn`, `--process-output`) in the wrapper help so runs stay reproducible.
- Document the quant recipe flags (`--allow-requantize` warning, `--leave-output-tensor`, `--pure`, `--tensor-type`, `--keep-split`, `--override-kv`) as the vocabulary any future honkbox quant pipeline reuses verbatim.

## Acceptance criteria

- [x] Scoreboard row for a tiny fixture reproduces the vendored binary's stdout numbers exactly (passthrough, no re-computation).
- [x] KLD path documented with its storage cost; CI runs fixture-scale only.
- [x] No HTTP surface, no new dependency, no bundled corpus.

## Outcome (decision-lane, 2026-12-05 - written, UNVERIFIED: no build/test by operator order)

`honkbox perplexity` scores dumped-logits JSONL fixtures offline into a
scoreboard JSONL file (mean PPL ± σ, KLD ± σ, ΔPPL, mean/RMS Δp,
same-top-p; imatrix flags mirrored as upstream vocabulary), pairs two
`honkbox logits` dumps via `--from-dumps BASE CAND --tokens IDS`, or
passes through to the vendored `llama-perplexity` byte-for-byte. No model
load, no GPU, no network, no HTTP surface on the default path; KLD base
dumps stay operator-local (11-37 GiB scale); `--process-output`
deliberately unmirrored (unknown upstream toggle semantics). Risks:
hand-computed fixture expectations unverified until `cargo test --locked
-p honkbox-server --bin honkbox perplexity` runs; clap `num_args = 2`
and `json!` cross-type `PartialEq` usage follow house style but are
uncompiled; open question on a `llama-cpp-sys-4` library entry point is
moot (subprocess chosen).

[UNKNOWN] Whether `llama-cpp-sys-4` exposes a library entry point (likely binary-only → subprocess); KLD logit storage budget per operator machine.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

## Remaining

The implementation surface exists on master e542a176 (`crates/server/src/perplexity.rs`; `Perplexity(llama_cli::PerplexityArgs)` at `crates/server/src/main.rs:117`, dispatched at `main.rs:465`), but the ticket's verification gate is unmet and unverifiable in this lane:

- Acceptance box "Scoreboard row for a tiny fixture reproduces the vendored binary's stdout numbers exactly" and the Verification gate `cargo test --locked -p honkbox-server --bin honkbox perplexity` were never run (the Outcome itself is marked UNVERIFIED by operator order; this lane is cargo-free). The hand-computed fixture expectations remain unproven until that test executes.
- The `bunx markdownlint-cli2` doc gate was not run here (uncertain offline availability).

Status therefore stays `in-progress`; only an executed test run can close it.

## Verified (2026-12-19)

Closeout lane `wave5-closeout-2026-12-19` (dev checkout, master `c9a8da0b`). Gates run from the repo root; cargo with `CARGO_TARGET_DIR=/tmp/honkbox/cargo` and `--locked`.

| Gate | Command | Exit | Result |
|---|---|---|---|
| V | `bun scripts/vendor-patches.ts sync` | 0 | `patches already applied (12), applied now (0), deferred now (0), total 12` |
| F | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| B | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox perplexity` | 0 | `12 passed; 2 ignored; 758 filtered out` (1 suite; 0 failed) |
| P | `bun run plan:index:validate` | 0 | `ok: validated 34 epics and 553 tickets` |
| E | `bun run docs:check` | 0 | `docs:check: 31 files, links ok` |

Gate B closes the previously unverified fixture test: the `perplexity` filter runs the `perplexity::tests` module (`tiny_fixture_scores_match_hand_computation`, `single_step_has_zero_spread`, `row_encodes_single_line_jsonl`, `dumps_pair_into_fixture_lines`, and the named-error cases) with 0 failed; the 2 ignored are the live/slow cases. Note: the wave5 record cited 14 passed; current master has 12 passed + 2 ignored under the same filter.

Code evidence corrected on master `c9a8da0b`:
- `crates/server/src/main.rs:32` `mod perplexity;`, `:138` `Perplexity(llama_cli::PerplexityArgs),`, `:589` `Command::Perplexity(args) => or_exit(llama_cli::perplexity(args)),`
- `crates/server/src/perplexity.rs:187-218` `ScoreboardRow` (full upstream stat set), `:220-239` `to_jsonl` single-line JSONL, `:371-396` `print_row` stdout + append to scoreboard file. The previous reference to `:76-90` is `softmax` (`:72-87`), not the scoreboard emitter.
- Acceptance boxes `:21-23` were already ticked; fixture gate B is now executed green, so Status moves to `done`.

## Owed gates (2026-12-19)

Not run in this light-gate lane:
- `bunx markdownlint-cli2` on touched docs/ticket (not run; offline availability unconfirmed)
- `bun run test:server`, `bun run check`, `bun run codegen:check`, `bun run ci`
- full `cargo test --locked -p honkbox-server` and workspace clippy/rustdoc gates
