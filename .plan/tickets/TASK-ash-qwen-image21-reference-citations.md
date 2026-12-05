# TASK: Cite Qwen-Image encoder and scheduler constants

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one dated decision note resolves (a) whether Qwen-Image-2.1 conditioning uses Qwen3-VL or Qwen2.5-VL and (b) the scheduler shift/mu values, each with an exact source path and line or weight-key citation; any value without a source is recorded as `[UNKNOWN]`, not chosen by guess. No code, weights, license decision or device work.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-qwen-image21-reference-citations.md`; no cargo command is claimed because no code is added.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/qwen-image21-remaining-gaps-2026-12-04.md` §"Next research"; `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §1.2 and §1.4; `crates/ash-backend/src/dit/vision_tower.rs:1-8,60`; `crates/ash-backend/src/qwen35_prefill_stub.rs:12`; `crates/ash-backend/src/krea2/turbo.rs:14-15,45`; `crates/ash-backend/src/qwen_image21.rs:1-8`.
Resources: no temp dirs, ports, databases, weights, GPU, network or build; the decision note is a gitignored `.tmp/research/` scratch file plus this ticket outcome.

## Scope

Two citation-only questions, both explicitly open in the source docs: the VL
generation for Qwen-Image 2.1 and the shift/mu constants for its flow schedule.
In-tree, the only landed vision tower is a Qwen3-VL-style CPU stub and the only
shared prefill producer is Qwen3.5; neither proves which encoder this family
uses. `INFERENCE`: a Qwen3-VL default guess is not sufficient without a
weight-key citation.

## Dedupe

The Qwen attention/prefix proof and the admission/license hardening ticket are
already done. This decision precedes any new conditioning or scheduler code and
does not reopen them.

Deferred; no Ash full-backend build in this cycle.

git issue: c64883a
