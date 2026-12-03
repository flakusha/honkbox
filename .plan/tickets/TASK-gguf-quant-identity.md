# TASK: Surface GGUF quant identity in registry metadata

Status: In Progress
**Scope:** GGUF quant identity + safetensors dtype distribution
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: `GgufMetadata` carries `general.file_type` / `general.quantization_version` as `Option` fields with byte-identical serialization when absent; safetensors probe adds a dtype-distribution summary; load-plan `quant` reads from metadata instead of guessing.
Verification: `cargo test --locked -p honkbox-registry`, `bun run test:registry`, `bun run codegen:check`
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md` §2, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G1, `crates/registry/src/metadata.rs:17-35`, `crates/registry/src/metadata/tests.rs:72`
Resources: tiny local GGUF/safetensors fixtures; no GPU, no network, no model downloads

## Change

- Add `file_type: Option<u64>` and `quantization_version: Option<u32>` to `GgufMetadata` (`metadata.rs:17-35`), both `skip_serializing_if None`; the probe test already parses `general.quantization_version`, so wire the read value through instead of dropping it.
- Add a safetensors dtype-distribution summary (sorted `(dtype, tensor_count)` pairs or a `quantized: bool` derived from non-float dtypes) — never infer from the filename.
- Feed the load-plan `quant` field (`TASK-llm-load-plan-admission`) from this metadata; unknown stays unknown, never a default guess.

## Acceptance criteria

- [ ] Fixture GGUF with `file_type 15` reports Q4_K_M-equivalent identity; older files without the KV report `None` and still serialize byte-identically to before.
- [ ] Safetensors with mixed F16/Q8 dtypes reports the distribution; display derives from header, not filename.
- [ ] No route, DTO, or capability change beyond the additive metadata fields; codegen green.

[UNKNOWN] Whether `general.file_type` is present on all in-the-wild GGUFs (older files predate it) — hence `Option`, never a hard requirement.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.
