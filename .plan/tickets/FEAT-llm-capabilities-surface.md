# FEAT: LLM capabilities + measured ceilings surface

Status: proposed
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `GET /v1/capabilities` and the web UI advertise the LLM features actually enabled in the running build (MoE cache, KV types, speculative modes, bench ceilings where measured) via `crates/api-types` DTOs with ts-rs codegen; no advertised flag exceeds measured truth; `bun run codegen:check` green.
Verification: `bun run codegen:check`, `bun run test:server`, `bun run lint:rs`, `bun run check`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 1 (harness supplies ceilings), §4 O-1/O-2/O-5/O-6; `FEAT-capabilities-api.md` (existing capabilities route contract); `TASK-llm-inference-feature-gating.md` (consumer of these flags)
Resources: operator axis 2 "build out on this app side"; generated TS under `packages/web-ui/src/gen/` never hand-edited (`AGENTS.md:19`)

## Change

- Extend the capabilities DTO: per-feature enabled flags derived from the
  actual build (cargo features + wrapper capability probing), not from
  aspirational config; include measured ceiling/t/s figures from
  `TASK-llm-bench-harness.md` where a number exists, absent otherwise —
  "no number" is a value, not a placeholder.
- Web UI capabilities panel renders the new LLM section from generated types.
- Truth rule: config default < measured capability; a knob compiled out of
  the vendored build must never read enabled.
- DTO/codegen/tests acceptance: ts-rs export regenerated, drift caught by
  `bun run codegen:check`; server test asserts the flags match the built
  feature set.

## Acceptance criteria

- [ ] DTO lands in `crates/api-types`, codegen green, no hand-edited `src/gen/`.
- [ ] Flags reflect compile-time + wrapper reality (e.g. no spec-decode flag when `MtpSession` is absent from the linked crate).

## Outcome

Capability flags this epic will add (all derive from compile probes / live
state in `capabilities_document`, per the `VISION_COMPILED` /
`AUDIOCPP_COMPILED` pattern — no prose flags): `features.moe_cache`
(`built` bool from the `llm-moe-cache` cargo feature + optional
`cpu_share` config echo), `features.spec_decoding` (`built` from
`llm-spec-decode` plus the advertised draft modes `mtp`/`eagle3`/`dflash`
and the `n_draft_max` bound), `features.kv_quant` (advertised `kv_cache_quant`
types — `f16`/`q8_0` today, widened by `TASK-llm-kv-type-widening.md` only
with measured KLD + t/s), and a `bench` object carrying the
`TASK-llm-bench-harness.md` ceilings/t/s medians per model family when a
number exists, absent otherwise — a missing measurement is omitted, never
advertised as truth.
- [ ] UI shows the LLM section without runtime probing hacks.