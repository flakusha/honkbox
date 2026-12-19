# TASK: Operator HF-to-GGUF converter recipe with provenance record

Status: done (2026-12-03; doc/provenance slice; operator rerun UNKNOWN)
Priority: P2
Epic: epic-llm-training
Owner: unassigned
Acceptance: Dated `.tmp/research/` recipe pins the converter rev, outtype
  matrix, and imatrix step for the training `merged-gguf` export path;
  import records converter rev + input/output digests in provenance;
  no torch/Python in the Rust workspace.
Verification: `bunx markdownlint-cli2` on the recipe note; recipe rerun
  by a second operator reproduces the digest (operator rerun UNKNOWN)
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md`
  §1, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G4,
  `.tmp/research/llm-training-support-2026-11-30.md` §4,
  `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/convert_hf_to_gguf.py:51-63`,
  `FEAT-llm-train-route.md`
Evidence: `.tmp/research/hf-gguf-converter-recipe-2026-12-03.md`
Resources: operator machine with torch + gguf-py; model + corpus paths
  operator-local; nothing in CI

## Change

- Write the recipe: converter rev matching the pinned llama.cpp,
  `--outtype` choice per target (`f16`/`bf16` base, `q8_0`/`tq1_0`/`tq2_0`
  noted with the ternary-quant thread), `--vocab-only` handling,
  imatrix-before-quantize step, and the KLD scoreboard check from
  `TASK-perplexity-scoreboard-cli`.
- Define the provenance record on import: converter rev, input dir digest,
  output digest, outtype, imatrix digest when used — the "converter +
  digest" field the model-identity doc requires.
- Unblocks the `FEAT-llm-train-route` T5 `merged-gguf` export path;
  adapter-only T5 needs no converter.

## Acceptance criteria

- [ ] Recipe rerun on the same inputs reproduces the output digest:
  UNKNOWN, operator rerun outstanding. Revision mismatch fails closed
  with `converter_revision_mismatch` (unit-tested).
- [x] No vendored Python, no workspace dependency, no HTTP surface;
  conversion documented as license-preserving (base-model license
  survives conversion).

Deferred 2026-12-19: the operator rerun is UNKNOWN per the status line (quiet cargo slot).

[FACT] Resolved: converter and gguf-py pin is llama.cpp
`1c2adc75f619d05efc5d49ce08eaaa96272ebfa2` (b12388 / v1.0.0), vendored
via `llama-cpp-sys-4` 0.12.0 (tarball sha256
`c682290d4dc7eeda1d446ffdd4cf471a830dc0ac16493972abe13e5b74b604a7`).

## Lane close-out (2026-12-03)

- Doc/provenance slice done: outtype matrix, imatrix-before-quantize flow,
  operator-only torch steps, KLD scoreboard link, and additive provenance
  fields (`converter_revision`, `input_sha256`, `outtype`,
  `imatrix_sha256`) with the output digest still `file_sha256`.
- Converter revision mismatch returns the named error
  `converter_revision_mismatch` (`ConversionProvenance`).
- [UNKNOWN] Second-operator rerun / digest reproducibility is NOT claimed;
  no model, corpus, torch, or GPU was available in this lane.


git issue: e2928af
