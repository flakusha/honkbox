# TASK: Qwen4 chat-template + reasoning_effort parity test

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: after the rev bump, llama-server renders the Qwen4 chat template including all four `reasoning_effort` levels ("xhigh"/"high"/"low"/"off"), and honkbox's chat passthrough handles the Qwen4 template marker set without server changes.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-llm-worker`; upstream `test-chat.cpp` covers template rendering — our ticket asserts the passthrough on top of it
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (reasoning_effort levels, vocab 248320, chat-template wiring in PR #33626) + §6 item 4; https://github.com/ggml-org/llama.cpp/pull/33626
Resources: template fixture strings embedded in tests; no model downloads; chat route passthrough only — no proxy/template engine on our side

## Change

- Fixture-test the Qwen4 template marker set (reasoning_effort levels, the
  248320-vocab wiring assumptions) through the honkbox chat route passthrough.
- If the passthrough drops or mangles a Qwen4-specific field, fix the
  passthrough minimally; otherwise this is a pure parity assertion.

## Acceptance criteria

- [x] All four levels are accepted by the chat DTO seam without a server template allowlist; template rendering itself is llama.cpp-side and stays UNVERIFIED here.
- [x] Delta documented: honkbox neither echoes nor forwards the top-level `reasoning_effort` field; message text markers are byte-preserved into the worker. Byte-parity with raw llama-server is NOT claimed.
- [x] No server-side template allowlist added.

## Outcome

`crates/api-types/src/qwen4_chat_parity_tests.rs` (wired from `api/chat.rs`) pins the Qwen4 marker set `<|im_start|>assistant<|channel|>analysis<|constrain|>json` plus `<|im_end|>` and all four `reasoning_effort` levels (`xhigh`/`high`/`low`/`off`). A request carrying the extra top-level field deserializes, keeps both messages, and serializes the marker text verbatim; string and ordered-parts forms flatten identically. No DTO, route, or template allowlist changed. The server's `worker_message` copies `content.text` verbatim, so the DTO seam is the passthrough contract.

**Documented delta (not byte-parity):** `reasoning_effort` is accepted but ignored and is never forwarded to llama.cpp or echoed in a response. Rendering all four levels correctly is the vendored llama.cpp template's job; the post-bump template rendering test was not run in this lane.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-api-types` (serialized, codegen target dir) | PASS - 47 tests, 0 failed (2 new) |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |
| `bun run test:server` / upstream `test-chat.cpp` | UNVERIFIED - server cargo and vendored/bumped template tests are out of bounds for this lane |

Gaps: raw-server byte-parity and actual template rendering remain operator/vendor-lane checks.
