# Tiny GGUF fixture plan (no downloads, no binaries in git)

CI downloads nothing and this repo carries no GGUF in git. That is still the default for every test: no test fetches a model. A local run may opt in with `HONKBOX_E2E_AUTO_DOWNLOAD=1` plus a mandatory `HONKBOX_E2E_DOWNLOAD_MAX_BYTES` ceiling; then the `ensure_model` helper (`crates/server/tests/support/fixture_model.rs`) fetches a pinned tiny fixture through honkbox's own `POST /v1/downloads` path into the managed models folder and re-discovers it by slug. CI never sets either flag. The bench
harness and the `logits` debug subcommand take a model selected with
`honkbox models show` (a registry slug like `llm:<path>` or the path it
prints; the `HONKBOX_BENCH_MODEL` environment variable overrides with an
explicit path or slug, and when it is unset the harness scripts refuse to
run rather than guess a model). The registry scans the `--data-dir` /
`HONKBOX_DATA_DIR` root.

## Pointing the harness at a local fixture

```sh
export HONKBOX_BENCH_MODEL=/path/to/tiny.gguf

# Deterministic logits dump (the KLD-gate input; ~seconds on CPU/lavapipe):
cargo run --locked -p honkbox-server -- logits \
  --model "$HONKBOX_BENCH_MODEL" \
  --prompt scripts/llm-bench/kld-prompt.txt \
  --top-k 64 --max-tokens 1 --out .tmp/logits-stock.json

# A/B bench against two running servers (stock vs patched build):
bun scripts/llm-bench/bench.ts --url http://127.0.0.1:8080 \
  --candidate-url http://127.0.0.1:8081 --model <slug> --n 5

# Needle + full-KV soak:
bun scripts/llm-bench/soak.ts --model <slug> --ctx-tokens 8192 \
  --needle-trials 5 --soak-minutes 5

# Roofline:
bun scripts/llm-bench/ceiling.ts --model-file "$HONKBOX_BENCH_MODEL" \
  --bandwidth-gbs <GB/s> --tflops <TFLOPS>
```

The pinned prompt file `kld-prompt.txt` next to this document is the fixed
prompt for every logits dump: same model + prompt + flags ⇒ byte-identical
JSON (greedy argmax, ties break to the lower token id), which is what the
per-patch KLD gate diffs.

## What qualifies as a fixture

Any local llama.cpp-readable GGUF small enough to load on the test device
in seconds — e.g. a sub-100M-parameter quantized model the operator
already has on disk (SmolLM/TinyLlama-class or smaller). Requirements:

- No network access at test time: the file must already be local.
- Never committed: keep it under a gitignored or out-of-tree path.
- Determinism: once a fixture is chosen for a KLD comparison, do not swap
  it mid-comparison; record its file size (and ideally sha256) in the run
  ledger output.

`--prompt` accepts a literal string or a file path (files win); a missing
model file is a loud exit-1.
