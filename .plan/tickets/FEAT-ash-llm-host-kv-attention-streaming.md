# FEAT: Host-KV attention streaming for ash LLM inference

Status: proposed
Priority: P2
Epic: epic-persistent-inference-cache
Owner: ash-llm lane
Acceptance: ash LLM decoder can run with K/V cache resident in host-visible (CPU) memory, streaming attention over it, for contexts whose KV exceeds device VRAM; bounded resident window with LRU eviction; device-resident fast path unchanged when KV fits; feature-gated `ash-llm-host-kv`.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm-host-kv`; parity vs device-resident KV at small context.
Links: `.tmp/research/millie-runtime-ash-llm-2026-12-03.md`, millie-runtime (llmsforall) attention streaming, `crates/ash-backend`.

## Change

Adopt the attention-streaming contract from millie-runtime: keep K/V in host (CPU) memory when VRAM is insufficient, stream attention over host-visible Vulkan memory, evict by bounded window. Opt-in; no change to default device-resident path.
