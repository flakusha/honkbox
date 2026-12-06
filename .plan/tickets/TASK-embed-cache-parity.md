# TASK: Embed-cache residency parity in the shared readout

Status: implemented (2026-12-06)
Priority: P2
Epic: epic-llm-expansion
Owner: embed-cache-parity lane (feat/p2-embed-cache-parity)
Acceptance: embed residents appear in the same residency readout with capacity/TTL/pin/bytes/drain fields and follow the same admit-before-load path, without folding `EmbedCache` into `SwapManager`.
Verification: `cargo test --locked -p honkbox-server embed`
Links: `.tmp/research/residency-extended-fields-2026-11-25.md` Candidate 3, `crates/server/src/swap.rs`, `FEAT-residency-control-plane.md`
Resources: per-test tmp dirs; `StubLlm` only; no GPU, no model downloads

## Change

- Extend the embed-cache entry/readout projection to `EmbedResidentInfo` (`slug`, `loaded_at`, `last_use_secs`, `pinned` default false, `in_use` best-effort via `Arc::strong_count`, `weights_bytes`, `measured` false until harness measures) with a `kind: "embed"` discriminator in the same readout shape.
- Route embed loads through the same admit-before-load check (`TASK-llm-load-plan-admission.md`); embed TTL reuses swap `max_ttl` until a dedicated knob exists.
- No shared-manager refactor: `EmbedCache` and `SwapManager` keep separate load paths and locking; equivalent fields plus shared readout shape only.

## Acceptance criteria

- [x] Embed entries project all 7 fields with the `kind: "embed"` discriminator (additive).
- [x] Embed loads follow the same admit-before-load path as chat loads.
- [x] No generic-manager merge, no per-slug embed pin config key, no cross-request KV column.
- [x] No GPU, checkpoint, download, or new dependency in any test.

## Outcome (2026-12-06, lane feat/p2-embed-cache-parity)

- `crates/server/src/swap.rs`: `EmbedEntry` records `loaded_at` and `weights_bytes` (registry-scan estimate at load); new `EmbedResidentInfo` (`slug`, `loaded_at`, `last_use_secs`, `pinned`, `in_use` via `Arc::strong_count`, `weights_bytes`, `measured` false, `ttl_secs`) projected by `EmbedCache::residency()`; `catalog_embed_loader` now builds an `LlmLoadPlan` and `admit`s it on `honkbox_residency::global()` before touching the model file, the same ordering as `catalog_llm_loader`.
- `crates/server/src/routes/runtime.rs`: `GET /v1/memory` appends embed residents to the shared `ResidentModel` list with `kind: "embed"`; `bytes_reserved` includes them.
- DTO unchanged (per this ticket): `ResidentModel` already carries `kind` as a free string, so no `api-types` or generated-OpenAPI/TS regeneration is needed; the `kind` doc comment in `crates/api-types/src/api/runtime.rs` still says "currently always `\"llm\"`" and was left alone rather than forcing a codegen cycle.
- Tests: unit residency test in `crates/server/src/swap_tests_identity/cache.rs`; route test (warm an embed resident, read `/v1/memory`) in `crates/server/tests/memory_readout_bytes.rs`.
- Not done (deliberately): no `EmbedCache`-into-`SwapManager` merge, no per-slug embed pin config key, no cross-request KV column. Embed evict-on-conflict still reuses the swap `Conflict` reason (the [UNKNOWN] above stands).

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] Whether embed evict-on-conflict needs a reason distinct from the swap `Conflict` reason; provisionally reuse one vocabulary.


git issue: 733afb6
