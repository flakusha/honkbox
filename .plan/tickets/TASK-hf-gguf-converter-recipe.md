# TASK: Operator HF-to-GGUF converter recipe with provenance record

Status: proposed
Priority: P2
Epic: epic-llm-training
Owner: unassigned
Acceptance: Dated `.tmp/research/` recipe pins the converter rev, outtype matrix, and imatrix step for the training `merged-gguf` export path; import records converter rev + input/output digests in provenance; no torch/Python in the Rust workspace.
Verification: `bunx markdownlint-cli2` on the recipe note; recipe rerun by a second operator reproduces the digest
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md` §1, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G4, `.tmp/research/llm-training-support-2026-11-30.md` §4, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/convert_hf_to_gguf.py:51-63`, `FEAT-llm-train-route.md`
Resources: operator machine with torch + gguf-py; model + corpus paths operator-local; nothing in CI

## Change

- Write the recipe: converter rev matching the pinned llama.cpp, `--outtype` choice per target (`f16`/`bf16` base, `q8_0`/`tq1_0`/`tq2_0` noted with the ternary-quant thread), `--vocab-only` handling, imatrix-before-quantize step, and the KLD scoreboard check from `TASK-perplexity-scoreboard-cli`.
- Define the provenance record on import: converter rev, input dir digest, output digest, outtype, imatrix digest when used — the "converter + digest" field the model-identity doc requires.
- Unblocks the `FEAT-llm-train-route` T5 `merged-gguf` export path; adapter-only T5 needs no converter.

## Acceptance criteria

- [ ] Recipe rerun on the same inputs reproduces the output digest; revision mismatch fails closed with a named error.
- [ ] No vendored Python, no workspace dependency, no HTTP surface; conversion documented as license-preserving (base-model license survives conversion).

[UNKNOWN] Exact `gguf-py`/`conversion` rev matching the pinned llama.cpp — resolved when the recipe is written, not now.
