# EPIC: llama.cpp Vulkan performance

Status: in progress
Priority: P1
Owner: unassigned
Research: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` (§1 ranked table, §3 Vulkan-build track, §4 own-side track),
`.tmp/research/raw-fork-survey-2026-12-02.md`,
`.tmp/research/raw-basinkv-obit-2026-12-02.md`,
`.tmp/research/raw-atomic-beellama-2026-12-02.md`

## Scope

Turn the fork-survey research into a measured, gated performance lane on the
vendored llama.cpp Vulkan build: a ceiling/soak bench harness first (the gate
for everything else), then the vendor bump 0.11.0 → 0.12.0 with a layered
patch process, then cheap config/wrapper wins (MoE expert cache, KV type
widening, model-based speculative decode) and operator surfaces
(capabilities honesty, feature gating). Every throughput number in the
research is self-reported on CUDA/HIP/UMA hardware; honkbox has no Vulkan LLM
baseline until step 1 runs (research §1, §5 item 9).

## Ordered steps

0. `TASK-llama-vulkan-default-downgrade.md` (P1, done 2026-12-11) — native
   llama Vulkan out of all default features; opt-in `llm-vulkan` (and the
   `release` set) restores it. Managed external llama-server is the
   supported Vulkan LLM route under defaults.
0. `TASK-llm-fallback-contract-p0.md` (P0, done 2026-12-11) — GPU P0 honesty:
   embed CPU-fallback parity with a deterministic contract test, and the
   whisper compiled-truth label (runtime Vulkan probe unavailable in vendored
   whisper-rs-sys 0.15). Evidence: `.tmp/intercom/FIXED-sigterm-p0-2026-12-11.md`.
1. `TASK-llm-bench-harness.md` (P0, done) — ceiling roofline, interleaved
   control/candidate bench, needle + full-KV soak, logits dump for the KLD
   gate. Gate for all later steps.
2. `TASK-vendor-llama-cpp-sys-bump-0.12.0.md` (P1) — bump the pin to 0.12.0
   (29 upstream ggml-vulkan commits + CPU-share MoE cache + DFlash2);
   `TASK-vendor-patch-stack-layering-kld-gate.md` (P1) is its process
   companion: layered F0–F4 patch naming with a per-patch KLD + t/s gate.
3. `TASK-llm-moe-cache-exposure.md` (P1, in progress) — safe wrapper builder for
   `moe_cache_size` / CPU-share; llm-worker policy.
4. `TASK-llm-kv-type-widening.md` (P2, in progress) — widen `KvQuant` behind measured KLD
   + t/s from step 1.
5. `TASK-llm-speculative-model-draft.md` (P2, in progress) — wire the wrapper
   `MtpSession`/`Eagle3Session`; ngram spike stays the draftless path.
6. `TASK-llm-prefix-kv-reuse.md` (P2, existing ticket, epic-llm-expansion) —
   prefix/KV reuse; `TASK-llm-kv-spill-policy.md` already exists and is not
   recreated here.
7. Operator axis: `FEAT-llm-capabilities-surface.md` (P1, in progress) — surface enabled
   features + measured ceilings in `/v1/capabilities` and the web UI;
   `TASK-llm-inference-feature-gating.md` (P2, done) — design decision: cargo
   features vs per-request `features` field.
8. Link-source lane: `FEAT-llama-cpp-sys-link-source.md` (done 2026-12-06),
   `TASK-llama-cpp-sys-prebuilt-identity-manifest.md` (done), and
   `TASK-llama-cpp-sys-link-source-gates.md` (in progress: negative-fixture table
   and narrow gate exit codes still open). No prebuilt artifact exists.

## Non-goals (research verdict rows 8–13)

KVarN, TurboQuant (measured ppl failure, research [C]), MLA/mallard, bounded
KV hot slab, NVMe expert streaming, NUMA split, two-GPU pipeline — all
deferred until the bench harness shows a measured need. CUDA/HIP kernel text
is never ported. No tooling change to `scripts/vendor-patches.ts` unless a
gate step proves one needed.

## Acceptance

No performance claim is accepted without a number from the step-1 harness on
the operator hardware: ceiling %, interleaved-control medians, needle pass
rate, soak stability. Every vendor patch is independently revertible, KLD-gated
against the unpatched build on a pinned tiny GGUF, and carries a provenance
header + NOTICE entry. Feature advertisement never exceeds the measured truth
(`/v1/capabilities`).

## Verification

Per-ticket commands first (`bun run test:server`, `cargo test --locked -p
honkbox-llm-worker`, `bun run codegen:check`, `bun scripts/vendor-patches.ts
sync --dry-run`, lavapipe build), then `bun run ci`. Real-GPU runs isolated
to one selected device; no CI downloads; `.tmp/` scratch only.

git issue: c62a6cb

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 6 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
