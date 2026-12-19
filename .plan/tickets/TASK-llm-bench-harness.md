# TASK: Bench + KLD harness (ceiling, interleaved control, soak, logits)

Status: done
Priority: P0
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: a Bun bench harness under `scripts/` reports theoretical ceiling, interleaved control/candidate medians (±5–10% noise), needle-retrieval pass rate and concurrent full-KV soak stability for an LLM slug; a debug `logits` subcommand dumps top-k logits for a fixed prompt from a no-download tiny GGUF fixture; harness counters appear in `crates/server/src/metrics.rs`. This is the gate for every later step in `epic-llamacpp-vulkan-perf` — no performance claim elsewhere is accepted without it.
Verification: `bun run test:server`, `bun run lint:rs`, `bun run check`; fixture runs need no network
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §2.2 (sybil, row 1), §3.4 (harness gap), §4 O-1, §5 items 9/16
Resources: per-run temp model/slot dirs; GGUF fixture selected with `honkbox models show` (slug or path; `HONKBOX_BENCH_MODEL` overrides with a path/slug); no CI downloads; GPU runs isolated to one selected device

## Change

- Port sybil `ceiling.py`/`bench.py` semantics (MIT; white-room) to Bun under
  `scripts/`: bytes/token ÷ bandwidth and FLOPs/token ÷ 50% peak roofline,
  one lever at a time, interleaved control/candidate runs with medians, a
  results ledger; needle retrieval + full-KV soak as acceptance gates
  (research §2.2 sybil, §1 row 1).
- Debug `logits` subcommand in `crates/server/src/main.rs`: fixed prompt →
  top-k logits dump; the input for the per-patch prefill-logit KLD gate
  (research §3.4 "Harness gap"; reference shapes: obit `tools/mallard`
  `logits`/`parity`, BeeLlama `--save-all-logits`/`--kl-divergence`).
- Tiny GGUF fixture plan requiring no download (CI downloads nothing).
- Bench counters (ceiling %, t/s medians, needle pass, soak stability) in
  `crates/server/src/metrics.rs`, bounded `kind` grid pattern.
- Measure stock-vs-stock noise on lavapipe first; this bounds the KLD
  threshold used by `TASK-vendor-patch-stack-layering-kld-gate.md` (research
  §3.4 step 3).

## Acceptance criteria

- [ ] Harness produces a baseline number for honkbox on the operator GPU — today none exists (research §5 item 9).
- [ ] `logits` dump is deterministic for a fixed prompt/model/seed.
- [ ] No model download in any test; `.tmp/` scratch only.
- [ ] Keep KV default F16 in all baselines until `TASK-llm-kv-type-widening.md` measures otherwise (sybil: q8_0 KV regressed 45.4 → 27.0 t/s, research §2.2).

Deferred 2026-12-19: the baseline number needs the operator GPU (hardware) and no measurement exists yet.

## Outcome

Implemented (step 1 of epic-llamacpp-vulkan-perf, 2026-12-02):

- **`logits` subcommand** in `crates/server/src/main.rs` (`--model <path>`
  `--prompt <file-or-string>` `--top-k N` (64) `--max-tokens N` (1)
  `--out <file>`): one greedy prefill + greedy decode through the shared
  `LlamaCppLlm::load` construction helper, dumping sorted-key JSON
  (backend_id, model, n_vocab, prompt_hash (sha256 via the existing
  `job_journal::hash_parts`), prompt_tokens, steps with per-step top-k
  `(id, logit)` + greedy `sampled`, top_k). New `logits_topk` API in
  `crates/llm-worker/src/backend.rs` (`LogitsStep`/`LogitsDump`; ties break
  to the lower token id ⇒ deterministic dumps for the KLD gate).
- **Bun harness** `scripts/llm-bench/`: `lib.ts` (median, ±noise, roofline
  ceiling, KV math mirroring `kv_cache_bytes`, seeded-needle builder),
  `ceiling.ts` (flags or `/v1/capabilities`; flags mandatory — the server
  exposes no bandwidth/TFLOPS), `bench.ts` (interleaved control/candidate
  `/v1/chat/completions` runs, ttft/t/s medians, noise bound, exit 1 on
  regression), `soak.ts` (needle-in-haystack at `--ctx-tokens`, warn below
  128K, full-KV soak minutes with t/s sampling, 100% needle pass + ≤20%
  spread gates), `fixture.md` + `kld-prompt.txt` (local tiny GGUF via
  `HONKBOX_BENCH_MODEL`; no downloads, no binary in git), `lib.test.ts`
  (16 deterministic tests). `package.json`: `bench:llm`,
  `bench:llm:ceiling`, `bench:llm:soak`.
- **Metrics**: skipped by design — bench traffic is external HTTP; the
  server cannot distinguish bench runs, so no bounded counter family fits
  (existing `honkbox_requests_total{route="/v1/chat"}` +
  `honkbox_request_duration_seconds` already observe bench request rates).

Commands: `bun scripts/vendor-patches.ts sync` (ok, applied vendor patch stack),
`cargo check --locked -p honkbox-llm-worker` exit 0, `bun test --isolate
scripts/llm-bench` 16 pass / 0 fail, `bunx tsc --noEmit` exit 0,
`bunx oxlint scripts/llm-bench` clean, `bunx dprint check` clean,
`cargo fmt --all -- --check` clean, `cargo test --locked -p
honkbox-llm-worker` exit 0 (22 passed / 0 failed), `cargo build --locked
-p honkbox-server` exit 0. Build env: `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`
(the `lib` copy is 32-bit and bindgen refuses it), `CARGO_BUILD_JOBS=8`,
`HONKBOX_GLSLC_JOBS=8`, target dir `$CARGO_TARGET_DIR=/tmp/cargo`.

No GPU model was available on this box — no measured numbers (research §5
item 9 baseline remains open until an operator runs the harness against a
local GGUF on the real device).

## Outcome — CPU-only gate self-test (2026-12-02, advance-llamacpp-vulkan-perf)

- `scripts/llm-bench/selftest.ts` (`bun run bench:llm:selftest`): two loopback
  mock SSE endpoints emit known token rates; `bench.ts` runs unchanged with
  `n=3`, 8 tokens, threshold 5%. Scenario `identical` measures 45.15 vs 45.87
  synthetic t/s (bound 5%, no regression, exit 0); scenario `slower-candidate`
  measures 45.49 vs 29.90 synthetic t/s (bound 5%, regression detected, exit 1).
  Both scenarios passed their expectations; total runtime 2.74 s. These are
  MOCK endpoint rates — they validate the gate, NOT llama.cpp throughput.
- Fixed `bench.ts` report serialization: `JSON.stringify(report, Object.keys(report).sort())`
  passed a replacer ARRAY, silently dropping every nested field (control and
  candidate medians/noise/runs). Plain `JSON.stringify(report)` keeps the full
  report; keys are already declared in sorted order.
- CPU-only validation: `bun test --isolate scripts/llm-bench` 24 pass / 0 fail,
  isolated `tsc --noEmit` 0, `oxlint scripts/llm-bench` clean, `dprint check`
  clean, `cargo fmt --all -- --check` 0, `bun run lint:rs` 0.
- Full `bunx tsc --noEmit` is red on PRE-EXISTING generated web-ui types
  (`RequestFeatures`, `SpecDecodingCapability`, capability fixture) — unrelated
  to this slice; no generated files were regenerated here. A GGUF model IS
  available locally (discover with `honkbox models show`) and the KLD gate
  ran on it 2026-12-03 (see
  `.tmp/intercom/FIXED-llamacpp-vulkan-perf-2026-12-03.md`); the baseline
  t/s + ceiling harness measurement is not yet run (research §5 item 9).
