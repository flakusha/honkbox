# FEAT: Context-length and KV-type guidance for 24 GB cards

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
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

- [ ] Suggestion present per shortlist fixture and within 24 GB (12 GB tier where applicable).
- [ ] No behavioral clamp added to request handling.
- [ ] Guidance documented in repo docs without implementation-detail narration.

## Non-goals

No KV-spill runtime changes; no measured-per-GPU tuning tables; no automatic quantization.
