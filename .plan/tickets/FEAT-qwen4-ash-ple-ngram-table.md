# FEAT: PLE n-gram table (lazy-mapped) for ash qwen4

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the ~20.5B-parameter Per-Layer N-gram Embedding table (layer 2, `ngram_size: 3`, 16 lookups/token, conv kernel 4) is consumed through sparse host reads with bounded staging — never eagerly materialized — and the published IQ4_NL table layout plus lookup+conv composition matches a synthetic CPU proof.
Verification: `cargo test --locked -p honkbox-ash-backend`; synthetic table fixture (small row count, same code path); memory-bound assertion test
Links: `.tmp/research/ash-moe-engram-cpu-offload-2026-12-11.md`; `.tmp/research/qwen4-support-2026-12-05.md` §1, §3 + §6 item 9; KV-spill precedent `TASK-llm-kv-spill-policy.md`; downstream consumer `FEAT-qwen4-ash-moe-cpu-offload.md`
Resources: full table never downloaded/bundled by CI — synthetic small-scale fixture only; real-table runs are operator-supplied, digest/source recorded; ties into KV-spill/mmap work

## Change

- N-gram hash/lookup path producing the 16 per-token row indices, then the
  gathered embedding + conv kernel-4 composition feeding layer 2.
- Storage: own the shared checkpoint-backed sparse row/range reader with
  checked `u64` offsets and caller-owned bounded staging. The routed-expert
  CPU-offload ticket reuses this reader; positioned `std::fs` reads are the
  correctness baseline and mmap is optional after measurement.
- Quantization: support the published IQ4_NL table layout through the GGUF
  dequant path. Other quantizations may refuse with a named unsupported error;
  IQ4_NL cannot be deferred while claiming compatibility with the published GGUF.

## Acceptance criteria

- [ ] Synthetic table (small rows, same code path) matches CPU golden.
- [ ] Memory bound proven: explicit staging/cache bytes stay within the declared bound independent of table rows; OS page-cache RSS is not presented as a deterministic allocation assertion.
- [ ] 16 lookups/token + conv kernel 4 composition verified by hand-fixture.
- [ ] IQ4_NL rows match an independent decode golden; every other unsupported type refuses with a named error (no silent fallback).
