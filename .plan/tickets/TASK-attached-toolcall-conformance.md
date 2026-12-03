# TASK: Tool-call and grammar conformance fixtures (native + attached)

Status: done
Priority: P3
Epic: epic-llm-training
Owner: unassigned
Acceptance: a fixture-level contract test drives the existing `LlmPipeline` seam for both the native and the attached backend: a `json_schema` request returns JSON that parses against the schema, an unknown tool name is a named refusal, and a grammar that cannot map is refused with a named error — never silently dropped.
Verification: `cargo test --locked -p honkbox-llm-worker`, `cargo test --locked -p honkbox-server --bin honkbox llm_attached`
Evidence: `cargo fmt --all -- --check` 0; `cargo test --locked -p honkbox-llm-worker` 0 (54 passed); `cargo test --locked -p honkbox-server --bin honkbox llm_attached` 0 (15 passed); `cargo check --locked -p honkbox-server --bin honkbox` 0. Gates used CARGO_TARGET_DIR=/tmp/cargo-honkbox, LIBCLANG_PATH=/usr/lib/llvm/23/lib64, HONKBOX_GLSLC_JOBS=8, CARGO_BUILD_JOBS=8, CARGO_INCREMENTAL=0, CARGO_BUILD_RUSTC_WRAPPER=env, and flock /tmp/cargo-honkbox/serialize.lock.
Links: `.tmp/research/llamacpp-remaining-surfaces-2026-12-03.md` §1 R5, `crates/llm-worker/src/lib.rs:105-123`, `crates/server/src/llm_attached.rs:199-225`, `FEAT-llama-server-client-backend.md` (tool calling mapped faithfully or refused), `TASK-llm-constrained-output-eval.md`
Resources: per-test temp dirs, port 0, `StubLlm`; no GPU, no model downloads, no network

## Change

- Pin the contract the attached-backend ticket already promises ("mapped faithfully or refused with a named error — never silently dropped") with fixtures instead of prose.
- Fixture 1 — schema to valid JSON: a `json_schema` request through `LlmPipeline` on the native backend and on the attached backend returns JSON that parses against that schema.
- Fixture 2 — unknown tool: a request naming a tool absent from the catalog is a named refusal on both backends; the attached backend must not forward an unknown tool to upstream and return a silent no-call.
- Fixture 3 — unmappable grammar: a grammar or schema the backend cannot map is refused with a named error on both backends, never downgraded to unconstrained text.
- No new seam: `LlmPipeline` (`crates/llm-worker/src/lib.rs:578`) is the only entry point; the attached backend's request mapping (`crates/server/src/llm_attached.rs:199-225`) is where the refusal surfaces. No route or DTO change.

## Acceptance criteria

- [x] Each fixture runs against the native and the attached backend, and a silent drop fails the test rather than passing it.
- [x] The unknown-tool case is a named error, not a fallback to `auto` and not a silent empty call list.
- [x] The tests add no new seam, no route, no DTO, and no model download or network access.

[UNKNOWN] Whether the upstream llama-server itself rejects an unknown tool name — the fixture records whichever behavior it observes, so the attached-side refusal stays honkbox's own contract.


git issue: 2f75c32
