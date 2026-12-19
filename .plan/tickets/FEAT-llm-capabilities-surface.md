# FEAT: LLM capabilities + measured ceilings surface

Status: in progress
Reopened 2026-12-19: No verification evidence for the DTO/codegen/UI boxes in the ticket.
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

## Outcome (2026-12-03, lane `feat/p0-plan-journal-templates`)

Written, UNVERIFIED — operator order 2026-12-03: no cargo or bun commands in
this lane, so nothing below was compiled or run. Only `rustfmt --edition
2024` and `bunx dprint fmt` / `bunx oxlint` ran on the touched files.

Already on master before this lane (evidence by inspection; unchanged since
the CI-green `92b3296`):

- DTO: `FeatureFlags.moe_cache`, `FeatureFlags.kv_quant` and
  `FeatureFlags.spec_decoding` (`SpecDecodingCapability`) in
  `crates/api-types/src/api/capabilities.rs`, exported in the committed
  `packages/web-ui/src/gen/api-types.ts` and `openapi.json`.
- Compiled truth: `capabilities_document` derives the flags from
  `MOE_CACHE_COMPILED` AND a llama.cpp chat pipeline AND a configured knob,
  from `kv_quant_types(llama)`, and from `SPEC_DECODE_COMPILED` AND a
  configured `[llm.spec_decode]` block
  (`crates/server/src/routes/capabilities.rs`); the chat gate validates
  against the same `LlmFeatureAdvertisement`
  (`chat_prep::validate_features`). Tests: `moe_cache_flag_needs_compile_and_config`,
  `kv_quant_types_advertise_by_backend_truth`,
  `spec_decoding_advertisement_is_compiled_truth` (unit) and
  `ash_llm_capabilities_are_honest`
  (`crates/server/tests/capabilities.rs`).
- Web UI: `packages/web-ui/src/capabilities.ts` walks EVERY generated field
  (no hand-maintained section list, no runtime probing), so
  `features.moe_cache`, `features.kv_quant` and `features.spec_decoding.*`
  already render from the generated types.

Added in this lane — speculative modes (the Acceptance line names
"speculative modes"; the document advertised none):

- `SpecDecodingCapability.modes: Vec<String>` (additive): the draft
  mechanisms this build can wire, wire order `mtp`, `eagle3`, `dflash` —
  exactly the sessions `crates/llm-worker/src/backend.rs` constructs under
  the `spec-decode` feature. Derived by `spec_decode_modes(compiled, llama)`:
  empty when the feature is compiled out or another backend serves chat, so
  a mode is never advertised above compiled truth.
- Tests: `spec_decoding_modes_advertise_only_wired_mechanisms` (unit),
  `modes == []` in `ash_llm_capabilities_are_honest` (integration),
  `features.spec_decoding.modes` in `fixtures/capabilities-v1.paths`, and
  `capability lines render the LLM feature section from generated types`
  (`packages/web-ui/src/capabilities.test.ts`).
- The `enabled` doc now states the real rule: compiled AND configured truth.

Bench ceilings: no `bench` object is implemented. No measured number exists
(`TASK-llm-bench-harness.md` Outcome: baseline not yet run) and the Bun
harness prints its report without persisting a ledger the server could read,
so there is nothing truthful to advertise; the document omits it, as
"absent otherwise" demands. A durable harness-to-server ledger contract is
the open design decision before a `bench` object can exist.

`packages/web-ui/src/gen/` already carries the `modes` doc in the bindings
regenerated by the main session in `856b281`; this lane did not run the
export itself, so `codegen:check` is still owed below.

Finalization must run, in order: `cargo test --locked -p honkbox-api-types`
(ts-rs export) then `bun scripts/codegen-openapi-check.ts`, `dprint fmt
packages/web-ui/src/gen`;
`cargo test --locked -p honkbox-server --test capabilities`; `cargo test
--locked -p honkbox-server capabilities`; `bun test --isolate
packages/web-ui/src/capabilities.test.ts`; `cargo clippy --workspace
--all-targets -- -D warnings`; `bun run codegen:check`; `bun run check`.

`Status` stays `in-progress` and the boxes stay unticked until those pass.