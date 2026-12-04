# FEAT: Tokenize / count-tokens endpoint for context-fit and prefix validation

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: `POST /v1/tokenize` returns token ids and count for a prompt against the resident chat model without running inference; exposed in OpenAPI, capabilities, and generated TS.
Verification: `cargo test --locked -p honkbox-server --bin honkbox tokenize`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W11, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/server/server.cpp:200-208`, `crates/llm-worker/src/backend.rs:505-514`
Resources: per-test tmp dirs, port 0, `StubLlm`; no GPU, no model downloads

## Change

- Add one route per the repo's one-route-per-ticket convention: `POST /v1/tokenize` (`{model, messages|prompt}` → `{tokens: u32[], count}`) using the same plan/tokenize path the n_ctx guard already runs; no inference, no sampler, no KV touched.
- Advertise in `Capabilities` additively; DTO in `crates/api-types`, TS via codegen; count honors the model's actual tokenizer including BOS and special-token policy (upstream `tools/tokenize/tokenize.cpp:180-185` semantics).
- Optional follow-up (split ticket, not this one): `POST /v1/chat/completions/input_tokens` for OpenAI-shape clients.

## Acceptance criteria

- [x] Tokenize of a known fixture returns the exact ids the n_ctx guard computes internally (shared helper, not two implementations).
- [x] Empty prompt and oversize prompt return 400 with the existing shape, never inference.
- [x] OpenAPI lists the route; `bun run codegen:check` green; no change to chat behavior or timings.

[UNKNOWN] Whether to also expose `/detokenize` and `/apply-template`; default skip unless a later slice proves trivial.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.


git issue: eddb09c
