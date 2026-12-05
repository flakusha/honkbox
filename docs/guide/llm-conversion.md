# Offline model conversion

`honkbox quantize` and `honkbox export-lora` are offline subprocess wrappers
around the vendored `llama.cpp` tools. Flags and stdout pass through
byte-for-byte. honkbox does not re-implement conversion, expose it over HTTP,
bundle a calibration corpus, or apply adapters at chat time. The operator
supplies all files and either puts the built tool (`llama-quantize` or
`llama-export-lora`) on `PATH` or passes `--binary <path>`.

## Two-phase quantization and the honesty gate

1. Build an importance matrix from the operator's calibration corpus with the
   upstream `llama-imatrix` tool. The corpus stays with the operator; honkbox
   ships no calibration data.
2. Quantize: `honkbox quantize BASE.gguf OUT.gguf Q4_K_M`
   with `--imatrix imatrix.dat`. Upstream flags `--allow-requantize`,
   `--tensor-type`, `--keep-split`, `--override-kv`,
   `--leave-output-tensor` and `--pure` pass through unchanged. A GGUF whose
   `general.file_type` already reports the requested quant is refused before
   the tool starts; `--allow-requantize` is the explicit override (and
   upstream warns about the quality loss).
3. Score base and result on the same prompts with the perplexity/KLD
   scoreboard. The artifact is only as honest as that measured delta; the
   wrapper makes no quality claim.

## Perplexity/KLD scoreboard

`honkbox perplexity --from-logits FIXTURE.jsonl --label MODEL --quant
Q4_K_M --scoreboard scoreboard.jsonl` scores one dumped-logits fixture
(one JSON object per line: `step`, `correct` token id, `base` and
`candidate` `[[id, logit], ...]` lists over the same token ids) and
prints one JSONL row with mean PPL ± σ, KLD ± σ, ΔPPL, mean/RMS Δp
and same-top-p. The row appends to the scoreboard file, so quant rows
accumulate into the same table the upstream perplexity README shows
for LLaMA-3-8B. No model loads: the default path is pure computation
over operator-supplied dumps.

Build the pair from two `honkbox logits` runs on the same prompt
(`--out` JSON) plus the true next-token ids (see
`fixture_from_dumps` in `crates/server/src/perplexity.rs`). Dumps
carry top-k only: a correct id outside every top-k is an honest
`perplexity_missing_correct` error, never a silent PPL. Passing
`--from-dumps BASE.json CAND.json --tokens IDS.txt` (one id per line)
pairs the dumps inside the subcommand instead of hand-writing the
fixture; `--from-logits` and `--from-dumps` together are rejected.
Keep KLD base
dumps operator-local — 11–37 GiB at LLaMA-2/3 scale; only tiny
fixtures belong in CI. Without `--from-logits` the subcommand passes
the mirrored upstream flags (`--kl-divergence`,
`--kl-divergence-base`, `--show-statistics`, `--no-ppl`,
`--output-frequency`, `--save-frequency`, `--in-file`, `--nextn`,
plus `--model`/`--prompt`/`--ctx-size`/`--batch-size`) through to the
vendored `llama-perplexity` binary byte-for-byte, with stdout
reproduced exactly and no re-computation.

## LoRA export is conversion only

`honkbox export-lora -m BASE.gguf --lora ADAPTER.gguf -o MERGED.gguf`
(or `--lora-scaled FNAME:SCALE,...`) merges adapters into a new GGUF through
the vendored `llama-export-lora` tool; the merged file re-probes as an
ordinary GGUF entry. There is no runtime adapter-load or apply path and no
chat-time use of adapters. Merging never clears the base model license: the
operator owns weight, tokenizer and adapter licensing and records their
source and digest.
