# TASK: Offline honkbox export-lora wrapper (conversion only)

Status: done (2026-12-04; feat/llama-cli-wrappers-2026-12-03)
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

- [x] The wrapper passes flags and stdout through byte-identically on a tiny fixture (passthrough, no re-computation).
- [x] The merged file re-probes as an ordinary GGUF entry; no runtime apply path, no HTTP surface, no bundled adapters.
- [x] No new dependency; the vendored binary is the only implementation.

[UNKNOWN] Whether `llama-cpp-sys-4` 0.12.0 exposes a library entry point (likely binary-only, so subprocess).

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license. Merging an adapter never erases the base-model license.

## Evidence

- `crates/server/src/llama_cli.rs`: `export_lora` delegates to
  `llama-export-lora` (`--binary` override, otherwise `PATH`), forwards
  `-m`/`--model`, `--lora`, `--lora-scaled FNAME:SCALE` and `-o`/`--output`,
  and copies child stdout bytes verbatim. Conversion only: no runtime apply,
  adapter load, HTTP surface, bundled adapter, or new dependency.
- Clap validation requires a model and at least one of `--lora` /
  `--lora-scaled`; help/validation tests cover both forms.
- Fixture-only shim test asserts exact argv/stdout bytes and re-probes the
  shim-written GGUF with `honkbox_registry::probe_quant_label`. Rust test
  names use underscores: `cargo test --locked -p honkbox-server --bin honkbox
  export_lora` runs 2 passed; the ticket-suggested `export-lora` spelling
  also exits 0 but matches 0 tests (no hyphen in Rust identifiers).
- Docs: `docs/guide/llm-conversion.md` (conversion-only boundary).
