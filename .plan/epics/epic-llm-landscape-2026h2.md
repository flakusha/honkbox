# EPIC: LLM landscape 2026H2 — validate open-weight models

<!-- markdownlint-disable MD013 MD060 -->

Status: in-progress
Priority: P0
Owner: unassigned
Research: `.tmp/research/llm-landscape-review-2026-12-05.md` (§0 vendored baseline, §1 family rows, §2 ranked shortlist, §3 gap table, §4 ticket table)

## Scope

Cover the open-weight LLMs released since August 2026 that (a) have real
community support (multiple quantizers, fine-tunes, LM Studio/Ollama/llama.cpp
day-one support) and (b) fit consumer hardware (≤24 GB VRAM quantized, or
32–64 GB system RAM, plus a ≤12 GB tier), and make honkbox load, validate and
truthfully advertise them. The vendored llama.cpp rev (`llama-cpp-sys-4`
0.12.0, 2026-11-15) already ships the loaders for most winners
(`qwen35`, `qwen35moe`, `gemma4`, `lfm2/lfm2moe/lfm3`, `mistral3`,
`granitehybrid`) but misses Ernie5_5, Molmo3, olmicro, Nemotron-Labs-Sigma and
the Qwen4 layer case (research §0, §3). Registry draft detection misses the
circulating `dflash2` token (research §3). Per-family validation,
multimodal-capability advertisement, KV/context guidance, spec-decode matrix
and the first ash-native hybrid/conv proofs round out the epic.

## Phases

1. **Phase 1 — vendor + fixtures (P0):** rev bump with an upstream-arch
   survey, registry fixtures for every shortlist arch, the `dflash2` bug fix.
2. **Phase 2 — validation + advertisement (P1):** per-family Vulkan smoke,
   multimodal capability advertisement, KV/context guidance for 24 GB.
3. **Phase 3 — depth (P2/P3):** spec-decode matrix, ash synthetic proofs for
   granite-4.2 hybrid + LFM3 conv-hybrid, Molmo3/ERNIE watch ticket.

## Ticket table

| Ticket | Type | Priority | Size | Status | Deps |
|---|---|---|---|---|---|
| `TASK-llm-landscape-vendor-bump-survey` | TASK | P0 | M | open | — |
| `TASK-llm-landscape-registry-fixtures` | TASK | P0 | S | done | — |
| `BUG-llm-landscape-dflash2-draft-token` | BUG | P1 | S | done | — |
| `TASK-llm-landscape-family-vulkan-smoke` | TASK | P1 | M | open | vendor bump survey |
| `FEAT-llm-landscape-multimodal-capabilities` | FEAT | P1 | S | done | family smoke |
| `FEAT-llm-landscape-kv-context-guidance` | FEAT | P2 | S | done | family smoke |
| `TASK-llm-landscape-spec-decode-matrix` | TASK | P2 | M | done | dflash2 fix, family smoke |
| `TASK-llm-landscape-ash-hybrid-proofs` | TASK | P2 | M | open | — |
| `TASK-llm-landscape-watch-molmo3-ernie` | TASK | P3 | S | open | vendor bump survey |

## Non-goals

Qwen4-35B-A3B support is its own epic (`epic-qwen4-support`); this epic only
cross-references the shared `qwen4exp` bump dependency. No model weight
downloads anywhere in CI; per-family smoke uses operator-supplied local
fixtures. No new llama.cpp loader code authored in-repo (upstream carries
arch support; we bump). No per-model hand-written capability allowlist in the
server — advertisement stays kind/feature-driven. No Windows/macOS validation,
no training lanes, no ash kernels beyond the two synthetic proofs in phase 3.

## Gates

`giwt plan check-links` exit 0; per-ticket unit/fixture tests green at the
vendored rev and after the bump; scoped `cargo test` for registry and worker
crates; `bun run check`; operator-run GPU smokes recorded in
`.tmp/intercom/` evidence files. No claim without a logged number.

## Licensing note

License posture per research §1: Qwen3.8/3.6, Gemma 4, Devstral-Small-2,
granite-4.2, Molmo3, olmicro are Apache-2.0; DeepSeek-V4.1 and GLM-5.3-Flash
are MIT; LFM2.5/LFM3, Nemotron-Bolt, Kimi, MiniMax, Qwen3.8-Flash-Next and
Mistral-Small-4 carry restrictive `other` licenses — advertise only what we
can redistribute references to, never weights.
