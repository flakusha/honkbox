# TASK: Offline honkbox quantize wrapper with imatrix delegation

Status: proposed
Priority: P3
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: Offline `honkbox quantize` subcommand delegates to the vendored `quantize` binary (subprocess, no Rust port); supports `--imatrix`, refuses requantize without `--allow-requantize` using G1 quant identity; imatrix corpus stays operator-local.
Verification: `cargo test --locked -p honkbox-server --bin honkbox quantize` (stub/fixture only), `bunx markdownlint-cli2` on touched docs
Links: `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G2, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/quantize/README.md:54-67`, `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W6–W9
Resources: operator-supplied model + calibration corpus paths; no CI model bytes, no new dependency

## Change

- Add a `quantize` CLI subcommand delegating to the vendored binary; mirror the upstream flag vocabulary (`--imatrix`, `--allow-requantize`, `--leave-output-tensor`, `--pure`, `--tensor-type`, `--keep-split`, `--override-kv`) so runs stay comparable with upstream recipes.
- Guard: when registry quant identity (G1) shows the input is already the requested type, refuse unless `--allow-requantize` is passed.
- Document the two-phase flow (imatrix on calibration corpus → quantize → KLD scoreboard from `TASK-perplexity-scoreboard-cli` as the honesty gate).

## Acceptance criteria

- [ ] Wrapper passes flags and stdout through byte-identically on a tiny fixture (passthrough, no re-computation).
- [ ] Already-quantized input without the flag fails with a named error before any subprocess spawn; no HTTP surface, no bundled corpus.

[UNKNOWN] Whether `llama-cpp-sys-4` 0.11.0 exposes a library entry point (likely binary-only → subprocess).

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license. Conversion never erases the base-model license.
