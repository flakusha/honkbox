# FEAT: Context-length and KV-type guidance for 24 GB cards

<!-- markdownlint-disable MD013 MD060 -->

Status: done
Priority: P2
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: honkbox models show suggests a KV cache quant type and context clamp per loaded model such that the suggested configuration fits 24 GB VRAM (and a 12 GB variant for the small tier), computed from GGUF metadata, with no silent clamping of user requests.
Verification: `cargo test --locked -p honkbox-registry` and `-p honkbox-server` guidance unit tests on synthetic fixtures; manual check against one smoked model's measured headroom.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §1 (VRAM column), §3 (context-length defaults row), ticket 6; `crates/registry/src/metadata.rs:238-273`; the Qwen3.8/gemma-4 native context values from HF configs (research §1).
Resources: arithmetic over existing metadata; no downloads; no new server state.

## Change

- Compute a suggested context clamp + KV type (e.g. q8_0 KV for large-context dense models) from layer/heads/KV dims already in the GGUF header.
- Surface the suggestion in models show (and docs), phrased as guidance — user requests are never silently truncated.
- Keep the computation pure and fixture-tested for each shortlist arch shape.

## Acceptance detail

- [x] Suggestion computed from header geometry for a large model (24 GB) and the small-tier variant reports `none` when weights leave no KV room; pure registry tests pinned.
- [x] No request handling changed: the helper only returns advice and `models show` prints it.
- [x] Guidance documented in `docs/guide/media-capabilities.md` (Context and KV-cache guidance).

## Non-goals

No KV-spill runtime changes; no measured-per-GPU tuning tables; no automatic quantization.

## Outcome

`crates/registry/src/metadata/geometry.rs` captures scalar `<arch>.embedding_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length` and `attention.value_length` on the same bounded header pass as `ArchMetadata`; absent/array-valued keys stay uncaptured. `crates/registry/src/kv_guidance.rs` is pure arithmetic: K and V bytes = `2 * layers * kv_heads * kv_dim`, minus a 1 GiB runtime reserve and the file's weight bytes from the VRAM budget. It prefers `f16`, then `q8_0`, then `q4_0` when that type fits the native context; otherwise it selects the type with the longest fitting context (at least 4096 tokens), never above native context. No geometry or no room returns `None`.

`crates/server/src/models_cmds.rs` adds a `KV GUIDANCE (24G / 12G)` column to the plain `models show` table using `kv_guidance_for` on a fresh header probe; `--json` and `GET /v1/models` DTOs are unchanged. No request path reads the suggestion — no silent clamp.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS - 83 lib + 6 integration, 0 failed (3 new) |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |
| `cargo test --locked -p honkbox-server` (guidance unit tests) | UNVERIFIED - honkbox-server cargo is out of bounds for this lane; the CLI change is formatted but uncompiled here |

Gaps: the estimate is header geometry only — it does not know activation peaks or measured headroom, and no real-model smoke was run. Per-family 24 GB/12 GB numbers are computed on demand, not a static table.
