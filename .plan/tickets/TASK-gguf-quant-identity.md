# TASK: Surface GGUF quant identity in registry metadata

Status: Done
**Scope:** GGUF quant identity + safetensors dtype distribution
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: `GgufMetadata` carries `general.file_type` / `general.quantization_version` as `Option` fields with byte-identical serialization when absent; safetensors probe adds a dtype-distribution summary; load-plan `quant` reads from metadata instead of guessing.
Verification: `cargo test --locked -p honkbox-registry`, `bun run test:registry`, `bun run codegen:check`
**Resolved:** 2026-12-03 on `feat/llama-quant-identity-2026-12-03` (worktree `tree/feat-llama-quant-identity-2026-12-03`, base master 58fd228). Gates with the lane env (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`, `HONKBOX_GLSLC_JOBS=8`, `CARGO_BUILD_JOBS=8`, `CARGO_INCREMENTAL=0`, `CARGO_BUILD_RUSTC_WRAPPER=env`, Cargo under `flock /tmp/cargo-honkbox/serialize.lock`): `cargo fmt --all -- --check` 0; `cargo test --locked -p honkbox-registry` 0 (57 unit + 6 integration); `cargo test --locked -p honkbox-llm-worker --lib` 0 (52); `bun run test:registry` 0; `bun run codegen:check` 0 (first run 101: stale shared-target registry rlib lacked the new re-export; forced a registry rebuild, re-ran 0; generated files unchanged).
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md` §2, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G1, `crates/registry/src/metadata.rs:17-35`, `crates/registry/src/metadata/tests.rs:72`
Resources: tiny local GGUF/safetensors fixtures; no GPU, no network, no model downloads

## Change

- Add `file_type: Option<u64>` and `quantization_version: Option<u32>` to `GgufMetadata` (`metadata.rs:17-35`), both `skip_serializing_if None`; the probe test already parses `general.quantization_version`, so wire the read value through instead of dropping it.
- Add a safetensors dtype-distribution summary (sorted `(dtype, tensor_count)` pairs or a `quantized: bool` derived from non-float dtypes) — never infer from the filename.
- Feed the load-plan `quant` field (`TASK-llm-load-plan-admission`) from this metadata; unknown stays unknown, never a default guess.

## Acceptance criteria

- [x] Fixture GGUF with `file_type 15` reports Q4_K_M-equivalent identity; older files without the KV report `None` and still serialize byte-identically to before.
- [x] Safetensors with mixed F16/Q8 dtypes reports the distribution; display derives from header, not filename.
- [x] No route, DTO, or capability change beyond the additive metadata fields; codegen green.

[UNKNOWN] Whether `general.file_type` is present on all in-the-wild GGUFs (older files predate it) — hence `Option`, never a hard requirement.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

## Work landed (2026-12-03)

- `GgufMetadata` adds `file_type: Option<u64>` and `quantization_version: Option<u32>`, both `skip_serializing_if = "Option::is_none"`; the previously dropped `general.quantization_version` KV is now read (u32 or u64) and wired through.
- `quant_label(&GgufMetadata)` maps llama.cpp file types (`15` → `Q4_K_M`); unknown numbers and absent KVs stay `None`. Public `probe_quant_label(&Path)` reads only that GGUF header at load time.
- `SafetensorsMetadata` adds sorted `dtype_counts: Vec<(String, u64)>` derived from header entries; `dtypes` is its key list. Filenames never inform identity.
- `LlmLoadPlan` carries `quant: Option<String>` with an unknown-safe builder/accessor; `catalog_llm_loader` sets it from `probe_quant_label(&path)` at the single load-plan construction site. No default guess.
- Focused tests cover file_type 15, absent-field byte-identical serialization, mixed F16/Q8 header distribution, helper absent/unknown cases, and load-plan unknown quant.


git issue: 878d7d3
