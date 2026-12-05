# TASK: Define Ash proof matrix and execution-home boundary

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one recorded framework decision defines the six required proofs per family (core block, scheduler/sampler, VAE round-trip, conditioning, admission, CPU-vs-Vulkan parity) and the execution-home boundary: native sd.cpp/Ash for simple topologies needing determinism, low latency or offline use, ComfyUI delegation for complex families and control-LoRAs; both homes coexist behind `SdPipeline`. No runtime, family availability claim, new route or proof execution is added.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-native-proof-framework.md`; no cargo command is claimed because no code is added.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-native-proofs-2026-12-04.md`; `.tmp/research/ash-sdcpp-vs-comfyui-2026-12-04.md`; `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §6; `crates/sd-core/src/lib.rs`; `crates/ash-backend/src/sd.rs:440`; `crates/ash-backend/src/moss_pipeline.rs:34-155`; `.plan/epics/epic-ash-native-families.md`.
Resources: none; decision-only, with no fixture, checkpoint, lease, GPU, network, port, database or build in this cycle.

## Scope

The proof matrix comes from the native-proof requirements doc; the boundary
comes from the sd.cpp-vs-ComfyUI applicability doc. This ticket records which
evidence is mandatory before a native claim and which families may stay
ComfyUI-only meanwhile. It does not assert that any family currently passes
those proofs. `[UNKNOWN]` all new-family parity, latency and VRAM numbers until
each family ticket produces evidence; `INFERENCE` only in the documented
home-selection rule.

## Dedupe

`TASK-ash-sd-numeric-parity-harness.md` owns the env-gated SD numeric harness;
`TASK-ash-family-readiness-markers.md` owns readiness vocabulary. This framework
does not create a second harness or readiness state, and it does not duplicate
the per-family proof tickets filed elsewhere.

Deferred; no Ash full-backend build in this cycle.

git issue: a49d70c
