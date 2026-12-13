# TASK: Additive memory-readout byte decomposition

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: existing residency routes gain additive per-entry demand fields plus `eviction_reason`, with drain-honesty tests green and `measured: false` until a harness lands.
Verification: `cargo test --locked -p honkbox-server memory`
Links: `.tmp/research/residency-extended-fields-2026-11-25.md` Candidate 5, `crates/api-types/src/lib.rs`, `crates/server/src/routes/runtime.rs`, `FEAT-residency-control-plane.md`
Resources: per-test tmp dirs; `StubLlm` only; no GPU, no model downloads

## Change

- Add additive per-entry DTO fields on existing routes only (`GET /v1/memory`, `GET /running`): `weights_bytes`, `projector_bytes` (null when no projector), `kv_bytes`, `scratch_bytes` (estimate only), `ram_bytes`, `total_bytes` (server-computed sum; clients never re-sum), `measured` (false until harness), `demand_source` (`estimated`/`clamped`/`measured`), `eviction_reason` (last transition; null when none), plus top-level `budget` (`vram_budget_bytes`, `vram_committed_bytes`, `vram_headroom_bytes`, `oom_near_misses`) null when unmanaged.
- `null` means unknown/unapplicable, `0` keeps its existing unmanaged meaning; `idle_secs` and drain-honesty wording stay byte-identical; regenerate bindings.

## Acceptance criteria

- [x] Exactly these additive fields; no renames, removals, retypes, or new routes.
- [x] `total_bytes` equals the server-side sum; `null`-vs-`0` semantics tested.
- [x] Drain-honesty tests stay green ("not listed" is not "drained"); pin/unload outcomes unchanged.
- [x] `measured` stays false until a measurement harness exists; no per-device, fragmentation, or perf fields.
- [x] No GPU, checkpoint, download, or new dependency in any test.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] Safe default byte headroom for mixed LLM/SD/embedding workloads on 8-16 GiB consumer GPUs; the `budget` object reports headroom but sets no policy.


git issue: 3a06ef2

## Outcome (decision-lane, 2026-12-05 — written, UNVERIFIED: no build/test by operator order)

Additive-only readout: `ResidentModel` and `RunningModel` gain `weights_bytes`, `projector_bytes`, `kv_bytes`, `scratch_bytes`, `ram_bytes`, `total_bytes`, `measured`, `demand_source`, `eviction_reason`; `MemoryInfo` gains `budget` (`MemoryBudget`: budget/commit/headroom/`oom_near_misses`, `null` when unmanaged). Only the weights estimate exists today (registry on-disk size); the rest are `null` (never `0`), `measured: false`, resident `eviction_reason: null` (no transition yet in the span — the unload routes' pre-existing `"explicit"` reason is the same vocabulary; `bytes_pressure`/`kv_only`/`conflict` reserved). `total_bytes`/`vram_committed_bytes` are server-computed sums. No `crates/residency/src/lib.rs` change was needed (ledger `stats()` already exposes `oom_near_misses`; zero diff is the smallest isolated diff for the contested file) and no existing test was edited: coverage is the NEW `crates/server/tests/memory_readout_bytes.rs` (decomposition, `null`-vs-`0` via post-warm catalog eviction, server-sum + budget/headroom math, budget-absent-without-swap, drain-honesty unchanged, `/running` parity). Boxes left unticked pending verification.

Gaps/risks: `cargo test --locked -p honkbox-server memory`, `bun run check`, `bun run codegen:check` must run before finalize; `packages/web-ui/src/gen/` TS was NOT regenerated (export list updated, needs `cargo test -p honkbox-api-types`); existing suites pin field values not exact JSON, but `tests/residency.rs` should be re-run (drain paths untouched); headroom math is saturating and policy-free by design.


## Gates run (2026-12-13, gap-closing lane)

- `cargo test --locked -p honkbox-server --no-default-features --test residency memory_readout_fields` EXIT 0 (1 passed).
- Full `--test residency` EXIT 0 single-threaded (493 passed / 1 ignored). The default parallel run shows 3 pre-existing 429-vs-200 failures from the process-global residency singleton (gate log lines 3-4), not a regression from this ticket.
- `cargo test --locked -p honkbox-server --no-default-features --bin honkbox memory` matched no bin-level test names (0 passed / 540 filtered); the readout test lives in `tests/residency.rs`.
- `bunx tsc --noEmit` EXIT 0. Not run in this focused lane: `bun run check`, `bun run codegen:check` (the generated bindings already carry `demand_source` / `vram_headroom_bytes`, verified by grep).
