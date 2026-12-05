# TASK: Correct stale Krea2 module declaration doc

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: the doc comment at `crates/ash-backend/src/krea2/mod.rs:1-4` no longer claims that no `mod krea2` declaration exists; it states the module is declared behind `ash-compute` but remains unwired to route, DTO, device lease, checkpoint loader and availability flag. No code, declaration, test, dependency or other file changes.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-krea2-module-doc-correction.md`; implementation wave (doc-only) check: `bun run spdx` and a direct read of the corrected comment; no cargo build is claimed.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §0.1 and §2.1; `.tmp/research/krea2-ash-vulkan-2026-12-04.md` §"Implementation plan"; `crates/ash-backend/src/krea2/mod.rs:1-4`; `crates/ash-backend/src/lib.rs:291`.
Resources: none; no temp dirs, ports, databases, models, GPU, network or build in this cycle.

## Scope

One doc-comment correction. The module is already declared at
`crates/ash-backend/src/lib.rs:291` under the `ash-compute` feature; the
claim in `krea2/mod.rs` is stale and repeatedly re-litigated in later research.
This is the cheap correction that unblocks honest Context sections for every
other Krea2 seam; no module wiring is added.

## Dedupe

`FEAT-ash-krea2-turbo-synthetic.md` owns the width-64 synthetic block, Turbo
8-step schedule and admission proof; this ticket does not extend that proof or
claim parity, pipeline, server wiring, VRAM floors or Fizgig pins. No such
numbers exist in-tree; any future value is `[UNKNOWN]`.

Deferred; no Ash full-backend build in this cycle. This doc fix may land in a
later plan wave, not this cycle.

git issue: e7013c5
