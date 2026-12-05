# TASK: Qwen4 chat-template + reasoning_effort parity test

Status: proposed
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

- [ ] Qwen4 template renders for xhigh/high/low/off reasoning_effort through our chat route.
- [ ] Chat responses with the Qwen4 template are byte-parity with raw llama-server on the same request (or the delta is documented and fixed).
- [ ] No server-side template allowlist added.
