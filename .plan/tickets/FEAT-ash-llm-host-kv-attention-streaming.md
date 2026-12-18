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

## Verified (2026-12-18, ash-p1 land — partial slice, gates pass)

- Landed on master `9ab9747c` (`e7abee54`/`0ec4cdf0`/`9ab9747c`;
  evidence `.tmp/intercom/FIXED-ash-p1-land-2026-12-18.md`): host-side
  `KvState` F16/Q8_0 storage + codecs, resident-KV masked-attention
  dispatch (`run_resident`, 3 shaders), COW prefix cache.
- Gates: fmt/check/clippy EXIT 0; ash-llm suite 530 passed (incl.
  unicode tables test fixed by `63545f34`).
- NOT satisfied yet: no `ash-llm-host-kv` feature gate in the landed
  diff, bounded-window LRU eviction and host-KV-vs-device parity at
  over-VRAM contexts unproven. Status stays `proposed`.
