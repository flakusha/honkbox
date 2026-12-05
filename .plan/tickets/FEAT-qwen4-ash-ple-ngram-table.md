# FEAT: PLE n-gram table (lazy-mapped) for ash qwen4

Status: proposed
Priority: P2
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the ~20.5B-parameter Per-Layer N-gram Embedding table (layer 2, `ngram_size: 3`, 16 lookups/token, conv kernel 4) is consumed via host-mapped/lazy storage — never eagerly resident — and the lookup+conv composition matches a synthetic CPU proof with bounded memory.
Verification: `cargo test --locked -p honkbox-ash-backend`; synthetic table fixture (small row count, same code path); memory-bound assertion test
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (`ple_layer_ids: [2]`, `ngram_size: 3`, 16 lookups/token, conv kernel 4, `ngram_vocab_size_base: 10,000,000`), §3 (llama.cpp lazy-loads PLE under `--lazy-mode auto`; GGUF card: PLE table at IQ4_NL in Q4_K_M) + §6 item 9; KV-spill precedent `TASK-llm-kv-spill-policy.md`
Resources: full table never downloaded/bundled by CI — synthetic small-scale fixture only; real-table runs are operator-supplied, digest/source recorded; ties into KV-spill/mmap work

## Change

- N-gram hash/lookup path producing the 16 per-token row indices, then the
  gathered embedding + conv kernel-4 composition feeding layer 2.
- Storage: host-mapped/lazy mapping of the table region (mmap or spilled
  slab), so VRAM stays bounded regardless of the 20.5B row count.
- Quantization note: operator tables may be IQ4_NL — decode through the
  landed gguf dequant primitives or defer quantized-table runs with a named
  unsupported error in the first pass.

## Acceptance criteria

- [ ] Synthetic table (small rows, same code path) matches CPU golden.
- [ ] Memory bound proven: peak resident table bytes ≤ declared slab bound in the test.
- [ ] 16 lookups/token + conv kernel 4 composition verified by hand-fixture.
- [ ] Quantized-table support is either proven or refused with a named error (no silent fallback).
