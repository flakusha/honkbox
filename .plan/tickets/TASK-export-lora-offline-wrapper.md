# TASK: Offline honkbox export-lora wrapper (conversion only)

Status: proposed
Priority: P3
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: offline `honkbox export-lora` delegates to the vendored `llama-export-lora` binary (subprocess, no Rust port), mirroring the `honkbox quantize` wrapper's flag and stdout passthrough; conversion only — no runtime LoRA apply, no chat-time adapter loading.
Verification: `cargo test --locked -p honkbox-server --bin honkbox export-lora` (stub/fixture only), `bunx markdownlint-cli2` on touched docs
Links: `.tmp/research/llamacpp-remaining-surfaces-2026-12-03.md` §1 R11, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G7, `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/tools/export-lora/README.md:1-30`, `TASK-honkbox-quantize-wrapper.md`
Resources: operator-supplied base GGUF and adapter paths; no CI model bytes, no new dependency

## Change

- Add an `export-lora` CLI subcommand delegating to the vendored binary; mirror the upstream flag vocabulary (`-m`/`--model`, `--lora`, `--lora-scaled FNAME:SCALE`, `-o`/`--output`) so runs stay comparable with upstream recipes.
- Same delegation shape as `TASK-honkbox-quantize-wrapper.md`: subprocess, stdout passthrough, offline, operator-local inputs.
- Conversion only: the wrapper merges adapters into a new GGUF file. It does not apply adapters at chat time and adds no runtime adapter-load path — that stays unfiled (R11) until an operator asks for it.

## Acceptance criteria

- [ ] The wrapper passes flags and stdout through byte-identically on a tiny fixture (passthrough, no re-computation).
- [ ] The merged file re-probes as an ordinary GGUF entry; no runtime apply path, no HTTP surface, no bundled adapters.
- [ ] No new dependency; the vendored binary is the only implementation.

[UNKNOWN] Whether `llama-cpp-sys-4` 0.12.0 exposes a library entry point (likely binary-only, so subprocess).

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license. Merging an adapter never erases the base-model license.
