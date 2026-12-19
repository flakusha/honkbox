# EPIC: Ash server wiring — ash as the default LLM backend

Status: proposed
Priority: P0
Owner: unassigned
Research: `.tmp/intercom/DECISIONS-ash-default-epic-2026-12-19.md` (D1-D4);
supersedes end-state of `PLAN-ash-default-feature-2026-12-18.md`;
INTERVIEW §1.1, §3 Q1/Q12/Q3.

## Goal

`--llm-backend ash` (direct-Vulkan) becomes the default LLM backend via
release-set -> Linux dogfood -> default (12-18 Stages 1-3). Default =
default-features build serves ash chat for supported families with zero
ash config; capabilities advertise exactly compiled+configured+measured;
llama.cpp is one config value away, forever.

## Scope

- Loader unification per family in `crates/server/src/backends.rs`
  (lazy+options where it exists, eager where not), byte-identical defaults.
- One `[llm.ash]` + capabilities slice: `CpuMoePolicy`/host-expert cache,
  `qwen4_mtp`, qwen35 KV dtype/GPU-attention, prefix budget; honesty rule
  compiled+configured+measured (`capabilities.rs:210-220` pattern).
- Feature-graph staging per OS (Linux first; win/mac gated on winmac
  S1/S2/S3/S4 + §5.2 sets). Step 0: audit `ash-llm->llm-vulkan` forward.
- llama.cpp retained as validation fast-path (dual-backend parity,
  child d) and app-level validation vehicle (D3).
- Metrics promotion of existing counters (drafted/accepted, ms, charged
  bytes incl. `StateBytes`) + golden test. No new instrumentation.
- Kill-switch: runtime config hatch + one-line feature rollback (child f).
- 8 GiB floor interface (D4): tiers calibrate at 8 GiB, refuse by name
  below by default; explicit max-performance bypasses tier caps
  (spelling: sister policy lane). Physical insufficiency still refuses.

## Non-goals

No new kernels (frameworks Top-5 owns Q4_K GEMV/coopmat/fusion). No
harness design (sister lane, D2). No KV disk format/session routes
(kv P1, other epic). No MTP algorithm work (mtp P0a/P0b/P1). No dense
CPU layer-split (offload P2). No win/mac runtime claims pre-winmac gates.
No multi-GPU/batch/ROCm-Metal (INTERVIEW M13). Grammar on ash stays
named-refusal (Q14 (i)) until MTP P0 numbers; harness records it.
SD1.5 is low-priority best-effort (operator decision 2026-12-19: checkpoint
C8 in `PLAN-measurement-e2e-dogfood-2026-12-19.md` downgraded) and does
not gate this epic.

## Ordered steps

1. (a) TASK-ash-server-loader-unification (P0)
2. (b) FEAT-llm-ash-config-capabilities (P0, incl. bool->policy prereq)
3. (e) TASK-ash-decode-metrics (P1, lands early — rows cite it)
4. (d) TASK-llm-dual-backend-parity-harness (P1)
5. (c) FEAT-ash-feature-graph-staging (P0)
6. (f) TASK-ash-default-kill-switch (P1, before any flip)
7. (g) TASK-ash-default-flip-gate (P0, evidence-only checklist)

## Acceptance ("ash is default")

- Default Linux build: ash chat on qwen35+qwen4exp fixtures + 1 real
  checkpoint/family, zero ash keys present.
- `[llm.ash]` round-trips config->loader->echo; absent keys byte-identical.
- Ash capability flag => compiled AND configured AND measurement row
  (mechanical test). Dual-backend parity green on recorded triples.
- Metrics golden pins new families; sustained 10-min 8 GiB row recorded.
- Kill-switch rehearsed on flip build; win/mac artifacts unchanged
  until S1/S2 / S3/S4 sign-offs (separate (g) entries).

## Floor interface (D4, consumed not owned)

8 GiB design/measure floor; below-floor refuses by name by default;
explicit max-performance request bypasses tier caps; device-bytes
insufficiency still refuses by name — never silent downgrade/fallback.

## Verification

Per-ticket Verification lines; epic-level `bun run check`,
`test:server`, `test:ash`, capabilities goldens, opt-in parity legs
(no CI downloads), per-OS default-feature link gate, build delta/stage.

git issue: 2fa90e7
